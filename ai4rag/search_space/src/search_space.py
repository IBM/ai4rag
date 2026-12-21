# -----------------------------------------------------------------------------
# Copyright IBM Corp. 2025-2026
# SPDX-License-Identifier: Apache-2.0
# -----------------------------------------------------------------------------
import itertools
from copy import copy
from typing import Any, Callable, TypeAlias

from ai4rag.search_space.src.default_search_space import (
    get_default_ai4rag_search_space_parameters,
)
from ai4rag.search_space.src.exceptions import SearchSpaceValueError
from ai4rag.search_space.src.parameter import Parameter
from ai4rag.utils.constants import AI4RAGParamNames, RetrievalConstraints

__all__ = ["SearchSpace", "AI4RAGSearchSpace"]


RuleFunction: TypeAlias = Callable[[dict[str, Any]], bool]


def _rule_chunk_size_bigger_than_chunk_overlap(combination: dict) -> bool:
    """Define whether combination passes selected criterion.

    Parameters
    ----------
    combination : dict
        Single node in the solutions space represented as a dict.

    Returns
    -------
    bool
        Whether combination passes selected criterion.
    """
    chunk_size = combination.get(AI4RAGParamNames.CHUNK_SIZE)
    chunk_overlap = combination.get(AI4RAGParamNames.CHUNK_OVERLAP)

    if chunk_size is None or chunk_overlap is None:
        raise SearchSpaceValueError("Chunk size and chunk overlap are required.")

    return chunk_size > 2 * chunk_overlap


def _rule_adjust_window_to_retrieval_method(combination: dict) -> bool:
    """Define whether combination passes selected criterion."""

    window_size = combination.get(AI4RAGParamNames.WINDOW_SIZE)
    retrieval_method = combination.get(AI4RAGParamNames.RETRIEVAL_METHOD)

    if retrieval_method is None or window_size is None:
        raise SearchSpaceValueError("window_size and retrieval_method are required.")

    if window_size == 0 and retrieval_method == "window":
        return False
    if window_size > 0 and retrieval_method == "simple":
        return False

    return True


def _rule_chunk_overlap_for_chunking_method(combination: dict) -> bool:
    """Enforce chunker-specific overlap constraints.

    - ``hybrid`` (DoclingChunker): overlap must be ``0`` — the chunker
      does not support overlap.
    - ``recursive`` (LangChainChunker): overlap must be ``> 0`` — splitting
      without overlap loses context between chunks.

    Parameters
    ----------
    combination : dict
        Single node in the solutions space represented as a dict.

    Returns
    -------
    bool
        Whether the overlap value is valid for the given chunking method.
    """
    chunking_method = combination.get(AI4RAGParamNames.CHUNKING_METHOD)
    chunk_overlap = combination.get(AI4RAGParamNames.CHUNK_OVERLAP)

    if chunking_method is None or chunk_overlap is None:
        return True

    if chunking_method == "hybrid":
        return chunk_overlap == 0

    return chunk_overlap > 0


def _rule_chunk_size_within_embedding_context_length(combination: dict) -> bool:
    """Check that chunk token count fits the embedding model's context length.

    Both chunkers (``LangChainChunker`` and ``DoclingChunker``) express
    ``chunk_size`` in tokens, so the comparison is direct.  A 10 % safety
    margin is applied to account for the approximation in the chunker's
    character-based token estimator (4 chars = 1 token).

    Parameters
    ----------
    combination : dict
        Single node in the solutions space represented as a dict.

    Returns
    -------
    bool
        Whether the chunk size fits within the embedding model's context length.
    """
    chunk_size = combination.get(AI4RAGParamNames.CHUNK_SIZE)
    embedding_model = combination.get(AI4RAGParamNames.EMBEDDING_MODEL)

    if chunk_size is None or embedding_model is None:
        return True

    context_length = getattr(getattr(embedding_model, "params", None), "context_length", None)
    if context_length is None:
        params = getattr(embedding_model, "params", None)
        if isinstance(params, dict):
            context_length = params.get("context_length")

    if context_length is None:
        return True

    return chunk_size <= context_length * 0.9


def _rule_search_mode_ranker_consistency(combination: dict) -> bool:
    """Ranker parameters must only be set when search_mode is 'hybrid'.

    When search_mode is 'vector' or 'graph', all ranker params must be sentinels
    (empty string for strategy, 0 for ranker_k, 1 for ranker_alpha).
    When search_mode is 'hybrid', ranker_strategy must be a non-empty string.

    Parameters
    ----------
    combination : dict
        Single node in the solutions space represented as a dict.

    Returns
    -------
    bool
        Whether combination passes selected criterion.
    """
    search_mode = combination.get(AI4RAGParamNames.SEARCH_MODE)
    ranker_strategy = combination.get(AI4RAGParamNames.RANKER_STRATEGY)
    ranker_k = combination.get(AI4RAGParamNames.RANKER_K)
    ranker_alpha = combination.get(AI4RAGParamNames.RANKER_ALPHA)

    if search_mode in ("vector", "graph"):
        if ranker_strategy or ranker_k or ranker_alpha not in (1, None):
            return False
        return True

    if search_mode == "hybrid":
        if ranker_strategy not in RetrievalConstraints.RANKER_STRATEGIES:
            return False
        return True

    return True


def _rule_ranker_k_for_rrf_only(combination: dict) -> bool:
    """ranker_k is only applicable when ranker_strategy is 'rrf'.

    For non-rrf strategies, ranker_k must be 0 (sentinel meaning unused).
    For rrf strategy, ranker_k must not be 0.

    Parameters
    ----------
    combination : dict
        Single node in the solutions space represented as a dict.

    Returns
    -------
    bool
        Whether combination passes selected criterion.
    """
    ranker_strategy = combination.get(AI4RAGParamNames.RANKER_STRATEGY)
    ranker_k = combination.get(AI4RAGParamNames.RANKER_K)

    if ranker_strategy is None or ranker_k is None:
        return True

    if ranker_strategy != "rrf" and ranker_k != 0:
        return False

    if ranker_strategy == "rrf" and ranker_k == 0:
        return False

    return True


def _rule_ranker_alpha_for_weighted_only(combination: dict) -> bool:
    """ranker_alpha is only applicable when ranker_strategy is 'weighted'.

    For non-weighted strategies, ranker_alpha must be 1 (sentinel meaning vector-only).
    For weighted strategy, ranker_alpha must not be 1.

    Parameters
    ----------
    combination : dict
        Single node in the solutions space represented as a dict.

    Returns
    -------
    bool
        Whether combination passes selected criterion.
    """
    ranker_strategy = combination.get(AI4RAGParamNames.RANKER_STRATEGY)
    ranker_alpha = combination.get(AI4RAGParamNames.RANKER_ALPHA)

    if ranker_strategy is None or ranker_alpha is None:
        return True

    if ranker_strategy != "weighted" and ranker_alpha != 1:
        return False

    if ranker_strategy == "weighted" and ranker_alpha == 1:
        return False

    return True


def _rule_graph_route_covers_requested_chunks(combination: dict) -> bool:
    """Each graph route must be able to supply the requested number of chunks."""
    route_k = combination.get(AI4RAGParamNames.ROUTE_K)
    number_of_chunks = combination.get(AI4RAGParamNames.NUMBER_OF_CHUNKS)
    return route_k is None or number_of_chunks is None or route_k >= number_of_chunks


class SearchSpace:
    """
    Class that represents a search space used hyperparameter optimization.

    Parameters
    ----------
    params : list[Parameter]
        List of Parameters, each of which is a parameter to optimize in hyperparameter optimization process.
    """

    def __init__(self, params: list[Parameter] = None, rules: list[RuleFunction] | None = None):
        self.params = params or []
        self._search_space = {param.name: param for param in self._params}
        self._rules = rules

    def __getitem__(self, item: str) -> Parameter:
        return self._search_space[item]

    def __setitem__(self, key: str, item: Parameter) -> None:
        for idx, param in enumerate(self.params):
            if item.name == param.name:
                self.params[idx] = item
        self._search_space[item.name] = item

    def as_list(self) -> list[Parameter]:
        """
        Get the list of parameter composing the search space.

        Returns
        -------
        list[Parameter]
            List of parameters composing the search space.
        """
        return list(self.params)

    def as_dict(self) -> dict[str, Any]:
        """Return dict representation of the search space.

        Returns
        -------
        dict[str, Any]
            Dict representation of the search space."""
        return {param.name: param.all_values() for param in self._params}

    @property
    def params(self) -> list[Parameter]:
        """Get params."""
        return self._params

    @params.setter
    def params(self, params: list[Parameter]) -> None:
        """Set params."""
        if len(params) != len({param.name for param in params}):
            raise SearchSpaceValueError("Parameters must have unique names.")

        self._params = params

    @staticmethod
    def _apply_rules(combinations: list[dict], rules: list[RuleFunction]) -> list[dict]:
        """
        Apply set of rules on the given combinations.
        Remove all solutions (nodes in the space) that do not meet criteria defined in rules.

        Parameters
        ----------
        combinations : list[dict]
            Possible combinations of parameters (nodes in the space of solutions).

        rules : list[RuleFunction]
            List of rules to apply on the combinations.

        Returns
        -------
        list[dict]
            Filtered combinations of parameters after applying rules.
        """
        indexes_to_remove = []

        for idx, combination in enumerate(combinations):
            for rule in rules:
                if not rule(combination):
                    indexes_to_remove.append(idx)
                    continue

        combinations = [combination for idx, combination in enumerate(combinations) if idx not in indexes_to_remove]

        return combinations

    @property
    def combinations(self) -> list[dict]:
        """Get all possible parameters combinations."""

        space_params = {param.name: param.all_values() for param in self.params}
        combinations = [dict(zip(space_params.keys(), values)) for values in itertools.product(*space_params.values())]

        if self._rules:
            combinations = self._apply_rules(combinations, self._rules)

        return combinations

    @property
    def max_combinations(self) -> int:
        """
        Calculate how many possible combinations could be evaluated based
        on the search space.

        Returns
        -------
        int
            Number of nodes in the hyperspace.
        """
        return len(self.combinations)


class AI4RAGSearchSpace(SearchSpace):
    """
    Class that represents the search space used for the RAG hyperparameters optimization.

    Parameters
    ----------
    params : list[Parameter]
        List of Parameter, each of which is a parameter to optimize in the ai4rag process.

    vector_store_type : str, default="milvus"
        Vector-store provider whose supported retrieval parameters should be
        used for unspecified dimensions.

    rules : list[RuleFunction]
        List of functions - called "rules" - that will be applied on each combination in the search space.
    """

    _base_rules = (
        _rule_chunk_overlap_for_chunking_method,
        _rule_chunk_size_bigger_than_chunk_overlap,
        _rule_adjust_window_to_retrieval_method,
        _rule_chunk_size_within_embedding_context_length,
        _rule_graph_route_covers_requested_chunks,
    )

    _hybrid_rules = (
        _rule_search_mode_ranker_consistency,
        _rule_ranker_k_for_rrf_only,
        _rule_ranker_alpha_for_weighted_only,
    )

    def __init__(
        self,
        params: list[Parameter] | None = None,
        rules: list[RuleFunction] | None = None,
        vector_store_type: str = "milvus",
    ):
        self.vector_store_type = vector_store_type
        default_search_space_parameters = get_default_ai4rag_search_space_parameters(vector_store_type)
        params = params or []
        self._validate_user_params(params)
        self._user_provided_param_names = {param.name for param in params}

        params = self._overwrite_default_search_space_with_user_provided_parameters(
            params, default_search_space_parameters
        )

        builtin_rules = self._base_rules + self._hybrid_rules
        _summed_rules = builtin_rules + rules if rules else builtin_rules
        super().__init__(params, _summed_rules)
        self._expand_default_graph_routes()
        self.validate_vector_store_compatibility()

    def __setitem__(self, key: str, item: Parameter) -> None:
        super().__setitem__(key, item)
        self._user_provided_param_names.add(item.name)
        if item.name == AI4RAGParamNames.NUMBER_OF_CHUNKS:
            self._expand_default_graph_routes()

    def _expand_default_graph_routes(self) -> None:
        if self.vector_store_type != "neo4j" or AI4RAGParamNames.ROUTE_K in self._user_provided_param_names:
            return
        default_route = next(
            param
            for param in get_default_ai4rag_search_space_parameters("neo4j")
            if param.name == AI4RAGParamNames.ROUTE_K
        )
        route_values = set(default_route.values)
        route_values.update(
            max(count, route)
            for count in self[AI4RAGParamNames.NUMBER_OF_CHUNKS].all_values()
            if isinstance(count, int) and not isinstance(count, bool) and count > 0
            for route in default_route.values
        )
        super().__setitem__(default_route.name, Parameter(name=default_route.name, values=tuple(sorted(route_values))))

    def _with_overridden_defaults(self, overrides: dict[str, Any]) -> "AI4RAGSearchSpace":
        """Fix default dimensions while retaining explicitly supplied parameters.

        Parameters
        ----------
        overrides : dict[str, Any]
            Parameter names and fixed values to apply to default dimensions.

        Returns
        -------
        AI4RAGSearchSpace
            A copy when defaults change, otherwise this search space.
        """
        overrides = {key: value for key, value in overrides.items() if key not in self._user_provided_param_names}
        if not overrides:
            return self
        result = copy(self)
        result.params = list(self.params)
        result._search_space = dict(self._search_space)  # pylint: disable=protected-access
        result._user_provided_param_names = set(self._user_provided_param_names)  # pylint: disable=protected-access
        for name, value in overrides.items():
            super(AI4RAGSearchSpace, result).__setitem__(name, Parameter(name=name, values=(value,)))
        result._user_provided_param_names.update(overrides)  # pylint: disable=protected-access
        result.validate_vector_store_compatibility()
        return result

    def validate_vector_store_compatibility(self) -> None:
        """Validate templates and retrieval modes for this search space's backend."""
        from ai4rag.rag.template.registry import get_template_spec

        provider = self.vector_store_type
        templates = self[AI4RAGParamNames.TEMPLATE_ID]
        if templates.param_type != "C" or isinstance(templates.values, (str, bytes)):
            raise SearchSpaceValueError("template_id must be a categorical parameter containing template IDs.")
        allowed = {"agentic_graph_rag"} if provider == "neo4j" else {"agentic_rag", "sequential_rag"}
        for template_id in templates.values:
            get_template_spec(template_id)
            if template_id not in allowed:
                raise SearchSpaceValueError(f"Template {template_id!r} is incompatible with backend {provider!r}.")
        modes = self[AI4RAGParamNames.SEARCH_MODE].all_values()
        allowed_modes = {"graph"} if provider == "neo4j" else {"vector", "hybrid"}
        if not set(modes) <= allowed_modes:
            raise SearchSpaceValueError(f"Backend {provider!r} requires search modes {sorted(allowed_modes)}.")

        graph_param_names = (
            AI4RAGParamNames.ROUTE_K,
            AI4RAGParamNames.GRAPH_SEMANTIC_WEIGHT,
            AI4RAGParamNames.ENTITY_PIVOT_LIMIT,
        )
        if provider != "neo4j" and any(name in self._search_space for name in graph_param_names):
            raise SearchSpaceValueError(f"Graph retrieval parameters are only supported by Neo4j: {graph_param_names}")
        if provider == "neo4j":
            route_k = self[AI4RAGParamNames.ROUTE_K].all_values()
            if any(not isinstance(value, int) or isinstance(value, bool) or value < 1 for value in route_k):
                raise SearchSpaceValueError("route_k values must be positive integers.")
            chunk_counts = self[AI4RAGParamNames.NUMBER_OF_CHUNKS].all_values()
            if (
                route_k
                and chunk_counts
                and all(isinstance(count, int) and not isinstance(count, bool) for count in chunk_counts)
                and max(route_k) < min(chunk_counts)
            ):
                raise SearchSpaceValueError("At least one route_k must be greater than or equal to number_of_chunks.")
            graph_semantic_weight = self[AI4RAGParamNames.GRAPH_SEMANTIC_WEIGHT].all_values()
            if any(
                not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= value <= 1
                for value in graph_semantic_weight
            ):
                raise SearchSpaceValueError("graph_semantic_weight values must be between 0 and 1, inclusive.")
            entity_pivot_limit = self[AI4RAGParamNames.ENTITY_PIVOT_LIMIT].all_values()
            if any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in entity_pivot_limit):
                raise SearchSpaceValueError("entity_pivot_limit values must be non-negative integers.")

    @staticmethod
    def _validate_user_params(params: list[Parameter]) -> None:
        """Validate parameters provided by the user, that will be later
        used for overriding the defaults.

        Parameters
        ----------
        params : list[Parameter]
            Parameters provided by the user.

        Raises
        ------
        SearchSpaceValueError
            Raised when some parameters are not recognized or required ones are missing.
        """

        required_params = (AI4RAGParamNames.FOUNDATION_MODEL, AI4RAGParamNames.EMBEDDING_MODEL)
        user_params = [param.name for param in params]
        missing_params = set(required_params) - set(user_params)

        if missing_params:
            raise SearchSpaceValueError(f"Missing required parameters in the search space: {missing_params}.")

        not_supported_params = [param for param in user_params if param not in AI4RAGParamNames]

        if not_supported_params:
            raise SearchSpaceValueError(
                f"Not supported parameters were given to the search space: {not_supported_params}."
            )

    @staticmethod
    def _overwrite_default_search_space_with_user_provided_parameters(
        params: list[Parameter],
        default_search_space_params: list[Parameter],
    ) -> list[Parameter]:
        """
        User-provided data has higher precedence than the defaults that's why we're overwriting the defaults here.

        Parameters
        ----------
        params : list[Parameter]
            List of parameters to build up this search space.

        default_search_space_params : list[Parameter]
            Default parameters to be considered.

        Returns
        -------
            Default search space overwritten and expanded (whenever necessary) with user-provided parameters.

        Raises
        ------
        SearchSpaceValueError
            When user provided unsupported parameter (not existing in the default search space).

        """
        user_params = {param.name: param for param in params}
        default_params = {param.name: param for param in default_search_space_params}

        selected_params_dict = default_params | user_params
        selected_params = list(selected_params_dict.values())

        return selected_params
