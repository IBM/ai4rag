# Core Components

This page provides detailed architecture documentation for the core components that drive ai4rag's optimization engine.

---

## Architecture Overview

The core layer consists of three primary components working together to execute RAG hyperparameter optimization:

```mermaid
graph TB
    A[AI4RAGExperiment<br/>Central Orchestrator]
    B[HPO Optimizer<br/>GAM or Random]
    C[Search Space Manager<br/>Parameter Definitions & Rules]

    D[Documents]
    E[Benchmark Data]
    F[RAG Components]
    G[Evaluators<br/>Unitxt + LLM Judge + optional RAGAS]

    D --> A
    E --> A
    C --> A
    A <--> B
    B -- suggests config --> A
    A -- evaluates config --> F
    F -- results --> G
    G -- score --> A
    A -- score --> B
```

---

## Experiment Engine

### AI4RAGExperiment

The `AI4RAGExperiment` class is the central orchestrator for the entire optimization workflow. It coordinates between the optimizer, RAG components, evaluation, and result management.

**Key Responsibilities:**

- Manage experiment lifecycle (initialization, execution, cleanup)
- Coordinate HPO optimizer with RAG pattern evaluation
- Handle vector store collection reuse and caching
- Execute Models Pre-Selection (MPS) when needed
- Stream results via event handlers

**Core Workflow:**

```python
from ai4rag.core.experiment.experiment import AI4RAGExperiment
from ai4rag.rag.vector_store import MilvusConfig  # or MilvusLiteConfig / PGVectorConfig

experiment = AI4RAGExperiment(
    documents=documents,
    benchmark_data=benchmark_data,
    search_space=search_space,
    optimizer_settings=GAMOptSettings(max_evals=20),
    event_handler=my_handler,
    vector_store_config=MilvusConfig.from_env(),
)

experiment.search()  # Execute optimization
```

**RAG Template Selection:**

Each candidate selects its template through the categorical `template_id` search parameter.
Vector backends (Milvus, Milvus Lite, pgvector) accept `agentic_rag` (default) or
`sequential_rag`; Neo4j requires `agentic_graph_rag` and graph search. Both agentic IDs
use `AgenticRAG`; sequential uses `SequentialRAG`. The selected ID is retained in
results and streamed patterns.

Model pre-selection always evaluates `AgenticRAG` with vector retrieval using temporary Milvus Lite,
regardless of the requested templates or backend. It can prune models that would
perform better with sequential or graph execution. Its ranking metric remains
`OVERALL_SCORE`, independently of the experiment's optimization metric. Model-count
thresholds and `skip_mps` remain available.

When inference returns agent conversations, each `EvaluationResult` retains them in
its optional `conversations` field alongside evaluation scores. They are available
through `experiment.results` and `EvaluationResult.to_dict()`. Pattern publication
reads them from that result and forwards them to the event handler, including
when the best warm-start candidate is renamed to `PatternA`. The experiment uses
`build_pattern_payload()` from `ai4rag.core.experiment.pattern_payload` to serialize
each published pattern. For Neo4j, `settings.graph_extraction` contains the
effective extraction settings. See [Event Handlers](../user-guide/event-handlers.md).

`ExperimentResults.get_best_evaluations()` sorts results by descending
`final_score`, placing `None` scores last. Its `k` argument limits the returned
tuple; `k=None` returns every result. An experiment with only unscored patterns
still returns those patterns, so callers should check the selected result's score.

### search() Method

The `search()` method is the main entry point that executes the optimization loop:

1. **Models Pre-Selection (MPS)** (optional):
   - Triggered when `len(foundation_models) > n_mps_foundation_models` or `len(embedding_models) > n_mps_embedding_models`
   - Evaluates all model combinations on a small sample (default: 5 benchmark questions)
   - Selects top N models based on `Metrics.OVERALL_SCORE`, independently of the experiment's optimization metric
   - Reduces search space by eliminating poorly-performing models early
   - Can be skipped with `skip_mps=True` kwarg

2. **Optimizer Initialization**:
   - Creates optimizer instance (default: `GAMOptimizer`)
   - Passes `objective_function` wrapper that calls `run_single_evaluation()`
   - Optionally warm-starts with `known_observations`

3. **Optimization Loop**:
   - Optimizer suggests next configuration
   - `run_single_evaluation()` evaluates configuration
   - Score returned to optimizer
   - Loop continues until `max_evals` reached

4. **Error Handling**:
   - Failed iterations captured via `ExperimentExceptionHandler`
   - Continues optimization despite individual failures
   - Final error summary available if all iterations fail

### run_single_evaluation() Method

This method evaluates a single RAG configuration and returns its optimization score:

```mermaid
sequenceDiagram
    participant Optimizer
    participant Exp as AI4RAGExperiment
    participant VS as VectorStore
    participant RAG as Selected RAG template
    participant Eval as Evaluator
    participant EH as EventHandler

    Optimizer->>Exp: run_single_evaluation(config)
    activate Exp
    Note over Exp: Resolve config.template_id through the template registry
    Note over Exp: Check results cache

    alt Config cached
        Exp-->>Optimizer: return cached score
    else Config not cached
        Note over Exp: Check if collection can be reused
        Exp->>VS: create or reuse collection
        activate VS
        VS-->>Exp: indexing complete
        deactivate VS
        Note over Exp: Register the completed collection for reuse

        Exp->>RAG: instantiate class selected by config.template_id
        activate RAG
        Note over RAG: Parallel query execution
        RAG-->>Exp: inference responses
        deactivate RAG

        Note over Exp: Multi-evaluator dispatch
        Exp->>Eval: evaluate responses (configured Unitxt, LLM Judge, RAGAS)
        activate Eval
        Eval-->>Exp: EvaluationMetricsResult
        deactivate Eval

        Exp->>EH: stream finished pattern
        Note over Exp: Cache evaluation result
        Exp-->>Optimizer: return optimization score
    end
    deactivate Exp
```

**Key Features:**

1. **Results Caching** compares the candidate's indexing and RAG settings with previous evaluations. `rag_params` includes `template_id`, so each template receives a separate evaluation.
2. **Collection Reuse** matches indexing settings across candidates and templates. Neo4j matches the extraction model and the settings used to define graph content. A collection becomes reusable after indexing succeeds, even if the candidate later fails during retrieval, generation, or evaluation.
3. **Parallel Query Execution**: Uses `ThreadPoolExecutor` (max 10 threads) for concurrent question processing
4. **Event Streaming**: Notifies event handler at each step (chunking, embedding, retrieval, generation, evaluation)
5. **Error Handling**: Wraps errors in domain-specific exceptions (`IndexingError`, `GenerationError`, `EvaluationError`)

**Parameters Extracted:**

- **Template**: `template_id`, resolved through the template registry
- **Chunking params**: `chunking_method`, `chunk_size`, `chunk_overlap`
- **Embedding params**: `model_id`, `distance_metric`, `embedding_dimension`, `context_length`
- **Retrieval params**: `retrieval_method`, `window_size`, `number_of_chunks`, `search_mode`, `ranker_*`
- **Generation params**: `model_id`, `context_template_text`, `user_message_text`, `system_message_text`

### Models Pre-Selection (MPS)

`AI4RAGExperiment.run_pre_selection()` uses `ModelsPreSelector` to evaluate model
combinations on a small benchmark sample:

```python
selected_models = experiment.run_pre_selection(
    foundation_models=foundation_models,
    embedding_models=embedding_models,
    n_records=5,
    random_seed=17,
)
```

**Process:**

1. Sample `n_records` questions from benchmark data (with `random_seed` for reproducibility)
2. Build a temporary Milvus Lite index for each embedding model and evaluate its
   combinations with foundation models using `AgenticRAG`. The embedding model
   handles request recovery. If indexing still fails, pre-selection skips that
   embedding model
3. Rank by `Metrics.OVERALL_SCORE`, independently of the experiment's `optimization_metric`
4. Select top `n_mps_foundation_models` and `n_mps_embedding_models`
5. During `search()`, update the search space with selected models

Pre-selection raises `PreSelectorError` if no model combination completes evaluation.

**Default Thresholds:**

- `n_mps_foundation_models = 3`
- `n_mps_embedding_models = 2`

**When to Use:**

- Large model search spaces (e.g., 10 foundation models × 5 embedding models = 50 combinations)
- Limited evaluation budget
- Want to eliminate clearly underperforming models early

---

## HPO Optimizers

All optimizers implement the `BaseOptimizer` interface and share common functionality:

### BaseOptimizer Interface

```python
class BaseOptimizer(ABC):
    def __init__(
        self,
        objective_function: Callable[[dict], float],
        search_space: SearchSpace,
        settings: OptimizerSettings,
    ):
        self.objective_function = objective_function
        self._search_space = search_space
        self.settings = settings

    @abstractmethod
    def search(self) -> dict[str, Any]:
        """Return best configuration with score."""
```

**Common Settings:**

```python
@dataclass
class OptimizerSettings:
    max_evals: int  # Maximum evaluations to perform
```

### GAMOptimizer

The **Generalized Additive Models (GAM)** optimizer is the recommended algorithm for ai4rag. It uses a two-phase approach:

**Phase 1: Warm-Start Exploration**

- Evaluates `n_random_nodes` configurations from the search space, ordered by `warm_start_strategy` (`"random"` — shuffle only; `"greedy"` — maximize coverage of every discrete value; `"balanced"` — round-robin over `fields_to_balance` combinations)
- Builds initial understanding of the objective function landscape
- Excludes already-evaluated combinations (important for warm-start via `known_observations`)
- Only the best successful evaluation from this phase is published as a result pattern (`PatternA`); the rest remain internal

**Phase 2: GAM-Guided Search**

- Trains a `LinearGAM` model on configurations with finite numeric scores, using factor (`f()`) terms for categorical columns and spline (`s()`) terms for numeric ones; random warm starts and categorical columns with unobserved values use spline terms
- Predicts scores for all remaining (unevaluated) configurations
- Selects top `evals_per_trial` configurations with highest predicted scores
- Evaluates selected configurations and updates training data
- Repeats until `max_evals` evaluations or `max_iterations` published patterns are reached

**Settings:**

```python
@dataclass
class GAMOptSettings(OptimizerSettings):
    max_evals: int = 20                                              # Total evaluation budget
    max_iterations: int | None = None                                # Cap on published result patterns
    n_random_nodes: int = 4                                          # Warm-start phase evaluations
    evals_per_trial: int = 1                                         # Evaluations per GAM iteration
    warm_start_strategy: Literal["random", "greedy", "balanced"] = "random"
    fields_to_balance: list[str] | None = None                       # Required when strategy="balanced"
    random_state: int = 64                                           # Random seed for reproducibility
```

**Algorithm Details:**

```python
def search(self) -> dict[str, Any]:
    # Phase 1: warm-start exploration
    self.evaluate_initial_random_nodes()  # Evaluate n_random_nodes per warm_start_strategy

    # Phase 2: GAM-guided search, bounded by both max_evals and max_iterations
    for _ in range(self._get_gam_iterations_limit()):
        self._run_iteration()  # Train GAM, predict, evaluate best

    # Return the best configuration with a finite numeric score.
    successful_evaluations = [
        evaluation for evaluation in self.evaluations
        if _is_finite_score(evaluation["score"])
    ]
    if not successful_evaluations:
        raise OptimizationError("Number of evaluations has reached limit. All iterations have failed.")
    return max(successful_evaluations, key=lambda evaluation: evaluation["score"])
```

**GAM Iteration Details:**

1. **Encode parameters** using a `LabelEncoder` per varying column (constant columns dropped)
2. **Train `LinearGAM`** on `(encoded_params, scores)` with finite numeric scores, with factor terms for fully-observed categorical columns and spline terms for numeric columns, random warm starts, or sparsely-observed categorical columns
3. **Predict scores** for all remaining unevaluated configurations
4. **Select top N** configurations with highest predictions (N = `min(evals_per_trial, remaining max_evals, remaining max_iterations)`)
5. **Evaluate** selected configurations via `objective_function`
6. **Update** `evaluations` and `_evaluated_combinations`

The implementation's `_is_finite_score()` helper excludes `None`, nonnumeric
values, `NaN`, and infinities from successful-evaluation counts, categorical
coverage, and best-result selection. Objective results that fail this check are
stored as `None`; known observations retain their stored scores and are filtered
when used. Failed evaluations still consume `max_evals` and are not retried.
If no finite training scores remain, or surrogate fitting raises NumPy's
`LinAlgError`, the GAM iteration logs a warning and skips prediction and evaluation.

**When to Use:**

- Medium to large search spaces (10+ combinations)
- Want intelligent exploration beyond random search
- Have evaluation budget for >4 evaluations

**Warm-Starting:**

```python
known_observations = [
    {"template_id": "agentic_rag", "foundation_model": model_a, "chunk_size": 512, ..., "score": 0.72},
    {"template_id": "agentic_rag", "foundation_model": model_b, "chunk_size": 1024, ..., "score": 0.68},
]

optimizer = GAMOptimizer(
    objective_function=objective_fn,
    search_space=search_space,
    settings=GAMOptSettings(max_evals=20, n_random_nodes=2),
    known_observations=known_observations,
)
```

- Pre-populates `evaluations` with known results
- Only observations with finite numeric scores count toward the `n_random_nodes` target and categorical coverage (the random phase can be skipped if enough successful observations are known)
- Excludes known combinations from random sampling candidates

### RandomOptimizer

A simple baseline optimizer that performs pure random search:

```python
@dataclass
class RandomOptSettings(OptimizerSettings):
    max_evals: int  # Only setting needed
```

**Algorithm:**

1. Shuffle all search space combinations
2. Evaluate first `max_evals` combinations
3. Return best score

**When to Use:**

- Very small search spaces (<10 combinations)
- Benchmarking against smarter algorithms
- Sanity checking search space definitions

---

## Search Space Manager

The search space system defines the hyperparameter search space and validates configurations against rules.

### Parameter Class

Represents a single optimizable parameter with type-specific constraints:

```python
@dataclass(frozen=True)
class Parameter(Generic[HashableT]):
    name: str
    param_type: Literal["B", "I", "R", "C"]  # Boolean, Integer, Real, Categorical
    v_min: Optional[int | float] = None       # For I/R types
    v_max: Optional[int | float] = None       # For I/R types
    values: Optional[Sequence[HashableT]] = None  # For B/C types
```

**Parameter Types:**

| Type | Description | Required Fields | Example |
|------|-------------|----------------|---------|
| **C** (Categorical) | Fixed set of values | `values` | `values=["simple", "window"]` |
| **I** (Integer) | Integer range | `v_min`, `v_max` | `v_min=128, v_max=2048` |
| **R** (Real/Float) | Float range | `v_min`, `v_max` | `v_min=0.0, v_max=1.0` |
| **B** (Boolean) | True/False | `values` | `values=[True, False]` |

**Examples:**

```python
# Categorical parameter
Parameter(
    name=AI4RAGParamNames.RETRIEVAL_METHOD,
    param_type="C",
    values=["simple", "window"]
)

# Integer parameter
Parameter(
    name=AI4RAGParamNames.CHUNK_SIZE,
    param_type="I",
    v_min=128,
    v_max=2048
)

# Real parameter
Parameter(
    name=AI4RAGParamNames.RANKER_ALPHA,
    param_type="R",
    v_min=0.0,
    v_max=1.0
)

# Categorical with complex objects (models)
Parameter(
    name=AI4RAGParamNames.FOUNDATION_MODEL,
    param_type="C",
    values=[OpenAIFoundationModel(...), OpenAIFoundationModel(...)]
)
```

**Hashability:** Parameters are immutable (`frozen=True`) and hashable, enabling efficient comparison and caching. Complex categorical values (like model objects) are hashed for comparison.

### SearchSpace Base Class

Generic search space manager with rule-based filtering:

```python
class SearchSpace:
    def __init__(
        self,
        params: list[Parameter] = None,
        rules: list[RuleFunction] | None = None
    ):
        self.params = params or []
        self._rules = rules
```

**Key Properties:**

- **`combinations`**: All valid parameter combinations after applying rules
- **`max_combinations`**: Total count of valid combinations

**Rule Application:**

Rules are functions that filter invalid parameter combinations:

```python
RuleFunction: TypeAlias = Callable[[dict[str, Any]], bool]

def _rule_chunk_size_bigger_than_chunk_overlap(combination: dict) -> bool:
    chunk_size = combination.get("chunk_size")
    chunk_overlap = combination.get("chunk_overlap")
    return chunk_size > 2 * chunk_overlap
```

Rules are applied sequentially to all combinations; any combination failing any rule is removed.

### AI4RAGSearchSpace

Specialized search space for RAG optimization with built-in validation rules:

```python
class AI4RAGSearchSpace(SearchSpace):
    def __init__(
        self,
        params: list[Parameter] | None = None,
        rules: list[RuleFunction] | None = None,
        vector_store_type: str = "milvus",
    ):
```

`milvus`, `milvus_lite`, and `pgvector` all support hybrid search, so the same validation rules and defaults apply across them regardless of which one is used at runtime. Passing `vector_store_type="neo4j"` instead selects Neo4j's graph-only defaults: `search_mode` is fixed to `"graph"`, `chunk_size`/`chunk_overlap` are fixed, and the hybrid ranker parameters are omitted (see [Search Space](../user-guide/search-space.md#default-parameters)).

At construction, `validate_vector_store_compatibility()` also checks that `template_id`
is categorical and contains registered IDs compatible with `vector_store_type`.
Vector backends accept `agentic_rag` and `sequential_rag` with vector/hybrid search;
Neo4j requires `agentic_graph_rag` with graph search. Set the search-space backend
to match the experiment's vector-store configuration.

**Built-in Validation Rules:**

**Base Rules (always applied):**

1. **Chunk overlap consistent with chunking method**
   - `chunking_method == "hybrid"` (DoclingChunker) requires `chunk_overlap == 0`
   - `chunking_method == "recursive"` (LangChainChunker) requires `chunk_overlap > 0`

2. **Chunk size > 2 × chunk overlap**
   - Ensures sufficient non-overlapping content

3. **Window size ↔ retrieval method consistency**
   - `window_size == 0` requires `retrieval_method == "simple"`
   - `window_size > 0` requires `retrieval_method == "window"`

4. **Chunk size within embedding context length**
   - Verifies `chunk_size <= context_length * 0.9` (both in tokens)
   - 10% safety margin accounts for tokenizer divergence

**Hybrid Search Rules (always applied — both `"milvus"` and `"pgvector"` support hybrid search):**

5. **Search mode ↔ ranker parameter consistency**
   - When `search_mode == "vector"`: all ranker params must be sentinels (`""`, `0`, `1`)
   - When `search_mode == "hybrid"`: `ranker_strategy` must be non-empty

6. **Ranker K for RRF only**
   - `ranker_k > 0` only when `ranker_strategy == "rrf"`
   - `ranker_k == 0` (sentinel) for all other strategies

7. **Ranker alpha for weighted only**
   - `ranker_alpha != 1` only when `ranker_strategy == "weighted"`
   - `ranker_alpha == 1` (sentinel, means 100% dense) for all other strategies

**Required Parameters:**

User must provide at minimum:

- `foundation_model` (Categorical)
- `embedding_model` (Categorical)

All other parameters have defaults that can be overridden.

**Custom Rules:**

Add your own validation logic:

```python
def _rule_small_chunks_for_qa(combination: dict) -> bool:
    """Prefer smaller chunks for Q&A tasks."""
    if combination.get("chunk_size", 0) > 1024:
        return False
    return True

search_space = AI4RAGSearchSpace(
    params=[...],
    rules=[_rule_small_chunks_for_qa]
)
```

**Combination Generation:**

```python
# Example: 2 models × 2 chunk sizes × 2 retrievals = 8 combinations
params = [
    Parameter(name="foundation_model", param_type="C", values=[model_a, model_b]),
    Parameter(name="chunk_size", param_type="C", values=[512, 1024]),
    Parameter(name="retrieval_method", param_type="C", values=["simple", "window"]),
]

search_space = AI4RAGSearchSpace(params=params)

# Generate Cartesian product, then filter via rules
combinations = search_space.combinations
# Returns: list of dicts, each dict is one valid configuration
```

---

## Component Interaction Flow

```mermaid
sequenceDiagram
    participant User
    participant Exp as AI4RAGExperiment
    participant MPS as ModelsPreSelector
    participant GamOpt as GAMOptimizer
    participant SS as AI4RAGSearchSpace

    User->>Exp: search()
    activate Exp

    alt Models Pre-Selection needed
        Exp->>Exp: run_pre_selection()
        Exp->>MPS: evaluate_patterns()
        activate MPS
        Note over MPS: Evaluate model pairs on sample
        MPS-->>Exp: evaluation complete
        Exp->>MPS: select_models()
        MPS-->>Exp: selected models
        deactivate MPS
        Exp->>SS: update search space
    end

    Exp->>GamOpt: initialize optimizer
    activate GamOpt
    GamOpt->>SS: get combinations
    activate SS
    SS-->>GamOpt: valid configurations
    deactivate SS

    Note over GamOpt: Phase 1 - Random Exploration
    loop n_random_nodes times
        GamOpt->>Exp: evaluate config
        Note over Exp: run_single_evaluation
        Exp-->>GamOpt: score
    end

    Note over GamOpt: Phase 2 - GAM-Guided Search
    loop Until max_evals reached
        Note over GamOpt: Train GAM and predict scores
        GamOpt->>Exp: evaluate best predicted config
        Note over Exp: run_single_evaluation
        Exp-->>GamOpt: score
    end

    GamOpt-->>Exp: best configuration
    deactivate GamOpt

    Exp->>User: results via event_handler
    deactivate Exp
```

---

## Extension Points

The core components are designed for extensibility:

### Custom Optimizer

Implement `BaseOptimizer` for custom optimization algorithms:

```python
class CustomOptimizer(BaseOptimizer):
    def search(self) -> dict[str, Any]:
        # Your algorithm here
        pass
```

Use via `search()` kwargs:

```python
experiment.search(optimizer=CustomOptimizer)
```

### Custom Search Space Rules

Add domain-specific validation:

```python
def _rule_custom_constraint(combination: dict) -> bool:
    # Your validation logic
    return True

search_space = AI4RAGSearchSpace(
    params=params,
    rules=[_rule_custom_constraint]
)
```

### Custom Exception Handling

The `ExperimentExceptionHandler` can be extended to customize error handling behavior for failed iterations.

---

## Performance Considerations

**Collection Reuse:**
- Vector store collections are reused when their indexing settings match. For Neo4j, the reuse comparison excludes extraction concurrency, retry, and failure-policy settings.
- A built index is recorded before retrieval starts, so a failed pattern still leaves it reusable
- Avoids re-embedding and re-indexing documents for identical chunking/embedding configs
- Significant speedup when search space varies only retrieval/generation params

**Results Caching:**
- Identical `(indexing_params, rag_params)` combinations return cached scores
- Prevents redundant evaluation when optimizer suggests same config twice

**Parallel Query Execution:**
- `ThreadPoolExecutor` with max 10 threads for concurrent question processing
- Balances throughput with server load
- Configurable via `max_threads` in `query_rag()`

**Batch Embedding:**
- `OpenAIEmbeddingModel.embed_documents()` processes up to 128 texts per request with per-batch recovery
- `embed_query()` processes one query with shorter retry waits. [Embedding model behavior](rag-components.md#openaiembeddingmodel)

**GAM Efficiency:**
- Uses `sklearn.preprocessing.LabelEncoder` for categorical parameter encoding
- Encodes once per search, reused for all iterations
- LinearGAM training is fast even for large search spaces (100s of combinations)

---

## Best Practices

1. **Start with MPS**: Let Models Pre-Selection eliminate poor models early when evaluating many model combinations

2. **Use GAMOptimizer**: Better than random search for search spaces with >10 combinations

3. **Warm-start when possible**: Reuse previous experiment results via `known_observations`

4. **Define focused search spaces**: Constrain parameter ranges based on domain knowledge to reduce search space size

5. **Monitor via event handlers**: Implement custom `BaseEventHandler` to track progress and debug issues

6. **Leverage collection reuse**: Structure search space to maximize indexing parameter reuse (e.g., vary only retrieval params)

---

## Next Steps

- [Data Flow](data-flow.md) - Detailed workflow analysis
- [RAG Components](rag-components.md) - RAG pipeline component details
- [Architecture Overview](overview.md) - High-level design
