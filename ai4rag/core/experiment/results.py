# -----------------------------------------------------------------------------
# Copyright IBM Corp. 2025-2026
# SPDX-License-Identifier: Apache-2.0
# -----------------------------------------------------------------------------
from dataclasses import asdict, dataclass
from typing import Any, Generator

from ai4rag import logger
from ai4rag.evaluator.base_evaluator import EvaluationData, EvaluationMetricsResult
from ai4rag.rag.vector_store.neo4j_utils import content_kg_extraction_config


def _reuse_signature(indexing_params: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return the subset of *indexing_params* that decides collection identity."""
    if not isinstance(indexing_params, dict):
        return indexing_params
    knowledge_graph = indexing_params.get("knowledge_graph")
    if not isinstance(knowledge_graph, dict):
        return indexing_params
    normalized_knowledge_graph = {key: value for key, value in knowledge_graph.items() if key != "extraction_config"}
    effective_config = knowledge_graph.get(
        "effective_extraction_config",
        knowledge_graph.get("extraction_config"),
    )
    return {
        **indexing_params,
        "knowledge_graph": {
            **normalized_knowledge_graph,
            "effective_extraction_config": content_kg_extraction_config(effective_config),
        },
    }


@dataclass(frozen=True)
class EvaluationResult:
    """
    Class holding data from single evaluation.

    Parameters
    ----------
    pattern_name : str
        Name of the RAG pattern created. Next names should be
        i.e. PatternA, PatternB, ..., PatternZ, PatternAA

    collection : str
        Name of the vector-store collection used for this evaluation.

    indexing_params : dict[str, Any] | None
        Subspace of hyperparameters used during indexing stage in the
        Retrieval Augmented Generation.

    rag_params : dict[str, Any]
        Subspace of hyperparameters used during inference stage in the
        Retrieval Augmented Generation.

    scores : EvaluationMetricsResult
        Evaluation output with aggregate metrics and per-question scores.

    execution_time : float
        Time in seconds how long did experiment take to run.

    final_score : float | None
        Optimization score, or ``None`` when the candidate could not be scored.

    conversations : list[dict[str, Any]] | None, default=None
        Agent trajectories for the evaluated cases. Full trajectories are kept
        once per pattern and are written to a dedicated artifact rather than
        embedded in every evaluation record.

    """

    pattern_name: str
    collection: str
    indexing_params: dict[str, Any]
    rag_params: dict[str, Any]
    scores: EvaluationMetricsResult
    execution_time: float
    final_score: float | None
    conversations: list[dict[str, Any]] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Cast instance to dict"""
        return asdict(self)


class ExperimentResults:
    """
    Class holding information about each run in the optimization process.

    Attributes
    ----------
    evaluations : list[EvaluationResult]
        Instances of each evaluation.

    evaluation_data : list[list[EvaluationData]]
        Data for evaluation, questions, ground truth answers and context references.

    Methods
    -------
    add_evaluation()
        Extend space with another evaluation step from the objective function.

    get_best_evaluations(k=None)
        Return k-best evaluations.
        If k is None all evaluations are returned sorted based on optimization metric score.
    """

    def __init__(self):
        self.evaluations: list[EvaluationResult] = []
        self.evaluation_data: list[list[EvaluationData]] = []
        self._collections: list[tuple[dict[str, Any], str]] = []

    def __len__(self) -> int:
        return len(self.evaluations)

    def __iter__(self) -> Generator[EvaluationResult, None, None]:
        yield from self.evaluations

    def add_evaluation(
        self,
        evaluation_data: list[EvaluationData],
        evaluation_result: EvaluationResult,
    ) -> None:
        """
        This method is responsible for adding searched point in the parameters space.

        Parameters
        ----------
        evaluation_data : list[EvaluationData]
            Data used to make evaluation. It is a list, as one instance
            of EvaluationData is per 1 question and answer.

        evaluation_result : EvaluationResult
            Instance containing information about single HPO run.
        """
        logger.info("Adding evaluation results and evaluation data to training results.")
        self.evaluations.append(evaluation_result)
        self.evaluation_data.append(evaluation_data)
        self.register_collection(
            indexing_params=evaluation_result.indexing_params,
            collection_name=evaluation_result.collection,
        )

    def register_collection(self, indexing_params: dict[str, Any], collection_name: str) -> None:
        """Record a built index so it can be reused even if its evaluation fails.

        Parameters
        ----------
        indexing_params : dict[str, Any]
            Indexing settings that produced the collection.

        collection_name : str
            Name of the collection/index in the vector store.
        """
        signature = _reuse_signature(indexing_params)
        if any(_reuse_signature(known_params) == signature for known_params, _collection in self._collections):
            return
        self._collections.append((indexing_params, collection_name))

    def evaluation_explored_or_cached(
        self, indexing_params: dict[str, Any], rag_params: dict[str, Any]
    ) -> float | None:
        """
        This method checks if an evaluation to certain params already exists.

        Parameters
        ----------
        indexing_params : dict[str, Any]
            Dictionary containing keys and values that are compared with
            previously used ones, to establish if the evaluation already done.

        rag_params : dict[str, Any]
            Dictionary containing keys and values that are compared with
            previously used ones, to establish if the evaluation already done.

        Returns
        -------
        float | None
            The final score of the evaluation if it exists, otherwise None.
        """
        signature = _reuse_signature(indexing_params)
        for evaluation in self.evaluations:
            if _reuse_signature(evaluation.indexing_params) == signature and evaluation.rag_params == rag_params:
                return evaluation.final_score
        return None

    def get_existing_collection(self, indexing_params: dict[str, Any]) -> str | None:
        """
        This method checks if a collection to certain params already exists.
        If so, returns the collection name.

        Parameters
        ----------
        indexing_params : dict[str, Any]
            Dictionary containing keys and values that are compared with
            previously used ones, to establish if the index already created.

        Returns
        -------
        str | None
            The collection name of the index if it exists, otherwise None.
        """
        signature = _reuse_signature(indexing_params)
        for known_params, collection_name in self._collections:
            if _reuse_signature(known_params) == signature:
                return collection_name
        for evaluation in self.evaluations:
            if _reuse_signature(evaluation.indexing_params) == signature:
                return evaluation.collection
        return None

    @property
    def collection_names(self) -> list[str]:
        """
        Return list of collection_names from the HPO run.

        Returns
        -------
        list[str]
            Collections/indexes names created during all HPO runs.
        """
        ret = set()
        for ev in self.evaluations:
            ret.add(ev.collection)
        for _, collection_name in self._collections:
            ret.add(collection_name)
        return list(ret)

    def get_best_evaluations(self, k: int | None = None) -> tuple[EvaluationResult, ...]:
        """
        Return k-best evaluations.

        Parameters
        ----------
        k : int | None, default=None
            Number of top-ranked evaluations to return. ``None`` returns all evaluations.

        Returns
        -------
        tuple[EvaluationResult, ...]
            Evaluations in descending order of optimization score.
        """
        ranked = sorted(
            self.evaluations,
            key=lambda evaluation: float("-inf") if evaluation.final_score is None else evaluation.final_score,
            reverse=True,
        )
        return tuple(ranked[:k])

    @staticmethod
    def create_evaluation_results_json(
        evaluation_data: list[EvaluationData],
        evaluation_result: EvaluationResult,
    ) -> list[dict[str, Any]]:
        """
        Create json made of evaluation results with proper data.

        Example file content::

            [
                {
                    "question_id": "0",
                    "answer": "<model's answer>",
                    "answer_contexts": [
                        {"text": "<content1_text>", "document_key": "document_1.pdf"},
                    ],
                    "metrics": [
                        {"name": "answer_correctness", "evaluator": "unitxt", "score": 0.79},
                        {"name": "overall_score", "evaluator": "custom", "score": 0.79},
                    ]
                },
            ]

        Parameters
        ----------
        evaluation_data : list[EvaluationData]
            Evaluation data to be used for the json generation.

        evaluation_result : EvaluationResult
            Evaluation result to be used for the json generation.

        Returns
        -------
        list[dict[str, Any]]
            json-like object with evaluation results.
        """
        scores_by_qid = {q["question_id"]: q["metrics"] for q in evaluation_result.scores["question_scores"]}

        conversations = evaluation_result.conversations
        conversation_ids: list[str | None] = (
            [conversation.get("conversation_id") for conversation in conversations]
            if conversations is not None and len(conversations) == len(evaluation_data)
            else []
        )
        if conversations is not None and not conversation_ids:
            logger.warning(
                "Conversation count (%s) does not match evaluation data count (%s); omitting conversation IDs.",
                len(conversations),
                len(evaluation_data),
            )

        data = []
        for index, ev in enumerate(evaluation_data):
            record = {
                "question": ev.question,
                "correct_answers": ev.ground_truths,
                "answer": ev.answer,
                "answer_contexts": [
                    {"text": text, "document_key": doc_id} for text, doc_id in zip(ev.contexts, ev.context_ids)
                ],
                "metrics": [
                    {"name": m["name"], "evaluator": m["evaluator"], "score": m["value"]}
                    for m in scores_by_qid.get(ev.question_id, [])
                ],
            }
            if conversation_ids and conversation_ids[index] is not None:
                record["conversation_id"] = conversation_ids[index]
            data.append(record)

        return data
