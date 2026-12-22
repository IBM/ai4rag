# Proposed design for Custom RAG experiments in ai4rag

AutoRAG will evaluate a deployed RAG application by sending the same benchmark questions to one endpoint under different request settings. The endpoint owns retrieval, tool execution, and generation. This is the implementation plan for ai4rag, which owns candidate preparation, inference, evaluation, and the pattern event. The integration section specifies what pipelines-components needs to supply and consume, including Connections, tracking, the final pattern file, and generated notebooks.

## 1. Python interfaces and component boundaries

| Proposed interface | Responsibility |
| --- | --- |
| `prepare_responses_search_space(endpoint_config, search_space_config)` | Validate the Responses configuration and compile its candidate sets. |
| `prepare_custom_search_space(endpoint_config, search_space_config)` | Validate the `http_json` request and mappings, then use the same candidate compiler. |
| `CustomSearchSpace` | Carry the validated endpoint configuration, expose `combinations` and `max_combinations` to HPO, and build a fresh effective request for a selected combination. |
| `CustomRAGExperiment(search_space, benchmark_data, *, endpoint_url, optimization_metric, optimizer_settings, api_key=None, evaluators=None, event_handler=None)` | Accept the runner's `GAMOptSettings` as the document experiment does. Validate the benchmark and objective, choose the protocol template, run the optimizer, and expose both attempt results and publishable patterns. Require an evaluator-qualified objective, including for a single candidate. |
| `create_endpoint_template(endpoint_config, *, endpoint_url, api_key=None)` | Construct `ResponsesRAGTemplate` or `CustomRAGTemplate` by protocol. Both expose `generate(question, *, request=None)` returning an answer and optional ordered passage texts. A supplied candidate request takes precedence over the configured base. The experiment and replay notebook use this same public entry point. |

Make `CustomRAGExperiment` a sibling of `AI4RAGExperiment`. The document experiment’s `search()` reads model lists for preselection, and its objective manages indexes, collections, and local retrieval. Its base template also requires a retriever, foundation model, chat, and streaming. The custom path needs a synchronous, single-question interface. Share evaluator dispatch, score merging, and event metadata through small functions. Give the custom experiment its own attempt result with candidate settings, status, duration, rows, and objective. This avoids manufacturing collection names or chunks to satisfy document-only result types.

Put `CustomSearchSpace` in `search_space/src/custom_search_space.py` and the two preparation functions in `search_space/prepare/custom.py`. Export the functions from `ai4rag.search_space.prepare` alongside the existing MaaS and direct-model functions. Both take parsed Python dictionaries with JSON values. Require the matching protocol and a request object. Require a mapping for `http_json` and reject a mapping for `responses`. Keep protocol validation callable without constructing a network client. Give the existing optimizers a small structural input type for `combinations` and `max_combinations`.

## 2. Preparing candidates and running HPO

1. Require a nonempty `candidate_sets` list. Expand each group's scalar values, nonempty lists, and inclusive stepped numeric ranges independently. Require a positive step and ordered bounds. Use decimal arithmetic for range expansion and check finite JSON numbers. Decode RFC 6901 escapes and array indices. Every override must target an existing string, number, or boolean and preserve its JSON type, including the distinction between boolean and number. Apply each group's overrides to the original request.
2. Represent a combination for GAM as a flat mapping of the union of tunable pointers to their effective scalar values. Fill omitted fields from the base request. For example, if one group changes only `/top_k` and another changes only `/alpha`, both optimizer rows contain both columns, and neither combines the groups' overrides. Deduplicate equivalent effective requests before HPO. A fixed request has one combination even when it has zero varying columns.
3. Keep grouping, ordering, and the base request in the serializable search-space report. Use stable enumeration for candidate identity and reproducible tests. Give GAM the whole distinct space before applying the evaluation budget. The current document report flattens each parameter to an independent value list, which would introduce combinations the endpoint owner did not request.
4. Use classic AutoRAG budgeting. The runner maps `optimization_max_rag_patterns` (default 5) to `GAMOptSettings.max_iterations`, the limit on published patterns. It supplies `max_evals` separately with room for warm-up, as the document runner does. GAM caps actual evaluations at the number of distinct candidates. For example, with four successful warm-up trials and four successful GAM trials, a run can publish the best warm-up result and all four GAM results within a five-pattern limit.
5. When any group is `{}`, schedule the original request as the first warm-up candidate, including when the publication limit is one. Preserve that intent through deduplication and search-space serialization. Add an optional first candidate to GAM's warm-up ordering. Execute it through the normal objective and account for its result when selecting the remaining warm-up candidates. Overlapping groups that yield the baseline share that evaluation. Evaluate a singleton directly. Record the baseline's row results and outcome even if it fails or another warm-up candidate scores higher.
6. Use classic publication rules. Score warm-up attempts on the objective, including its constituents when the objective is `custom:overall_score`. Complete the best successful warm-up candidate's remaining eligible metrics from its saved responses and publish it once. Successful GAM candidates occupy the remaining output slots. Keep attempt order, phase, and baseline identity in the run results. Use the existing pattern naming and iteration convention for published results and the distinct space size for `max_combinations`.
7. A candidate-local failure consumes an evaluation attempt. Retain available rows and a sanitized reason, then continue within the evaluation ceiling. A run-wide configuration or Connection authorization failure ends the run. Rank published patterns by descending objective mean, with attempt order breaking ties. If none qualifies, return a failed run with diagnostics.

## 3. Endpoint behavior and replay

| | `ResponsesRAGTemplate` | `CustomRAGTemplate` |
| --- | --- | --- |
| Transport | Use the pinned OpenAI SDK's synchronous Responses create operation, with access to the HTTP status and parsed response. Preserve gateway prefixes and an explicit terminal version segment such as `/v1` or `/v2`. Append `/v1` to an unversioned base, then let the SDK append `/responses`. Other version paths must still speak the supported Responses contract. | Use a small synchronous `httpx.Client` wrapper to POST JSON to the exact configured HTTPS operation URL. |
| Request | Start from the selected request and set `input` to the question, `stream=false`, and `store=false` on a fresh body. Reserve these fields for the engine. Validate supported stateless, server-executed settings before the SDK call. Pass user configuration as body fields only. | Replace the string at `mapping.question` on a fresh request. Resolve `mapping.answer` from the response root. When configured, resolve `contexts.path` from that root and `contexts.text` relative to each array item. Support an empty item-relative pointer for an array of strings. |
| Answer | Require HTTP 200 and a completed `response`. Read the final assistant message and join its `output_text` blocks in order. Respect an explicit final-answer phase and reject commentary-only, refusal-only, incomplete, and client-action-required results. | Require HTTP 200, valid JSON, and a nonblank string at the answer pointer. A malformed answer or a present context field of the wrong type is a response-contract failure. |
| Passages | Enable passage metrics when the fixed request declares `file_search` and includes `file_search_call.results`. Collect nonblank `results[].text` from completed file-search calls in returned order. Web search and server-completed MCP can participate in answer-based evaluation. | Enable passage metrics when both context pointers are configured. Preserve the endpoint's order and emit text-only contexts. |

In a mock of OpenAI SDK 2.53.0, `response.output_text` concatenated an intermediate message and the final message. Selecting the final message returned the intended answer. The SDK exposes file-search result text. Its typed web-search source exposes a URL. A URL, citation, or title cannot establish which passage the model used. Defer web passage scoring until a supported payload supplies actual text and a fixture verifies its meaning. Fetching a cited page later would evaluate different evidence.

Both clients require HTTPS, including for cluster endpoints, verify certificates against configured trust roots, reuse a connection pool, use a finite timeout, reject redirects, and disable automatic POST retries. One question produces one endpoint call. Bind the optional bearer token to the selected Connection. Exercise unauthenticated mode with ambient OpenAI credentials and custom headers present. The existing MaaS factory probes `models.list()` and applies different URL rules, so construct the endpoint client directly. Declare `httpx` as a direct dependency when importing it in the new transport.

Validate fixed request fields and every override before accepting the space. Freeze the question target and Responses tool identities, destinations, permissions, data sources, filters, `tool_choice`, and `include`. Reject embedded credentials, MCP authorization and headers even when empty, SDK transport options, and credential-bearing URLs. Apply credential checks to custom JSON, while the endpoint enforces authorization on its application-specific fields. Expose field paths and reasons in diagnostics. Keep raw bodies, credentials, and candidate values out of diagnostic logs, including the existing GAM objective logging. The submission layer must run equivalent validation before KFP persists parameters. The engine repeats validation on execution and replay.

## 4. Benchmarks and comparable scores

Add an explicit custom benchmark mode to the S3 loader and in-memory benchmark validator. Require a nonempty benchmark with a question and at least one reference answer per row, as in the classic format. Accept and discard optional `correct_answer_document_keys` for this mode. Evaluate the same supplied rows for every candidate, retaining positional question IDs so duplicate questions can have different references. Configure the pipeline loader to use the full benchmark. Keep strict document validation as its default.

Resolve the metric set once, before sending a benchmark request. Fix evaluator models for the run. A custom objective must match an eligible pair of evaluator and metric name. The pipeline can use the same eligibility logic during submission when the benchmark and evaluator capabilities are available.

| Metric | Eligibility for a custom run |
| --- | --- |
| `unitxt:answer_correctness` | Reference answers. |
| `unitxt:faithfulness` | Configured passage text. |
| `ragas:faithfulness` | Configured passage text and an evaluation LLM. |
| `ragas:context_precision`, `ragas:context_recall` | Ordered passage text, reference answers, and an evaluation LLM. |
| `ragas:answer_relevancy` | Evaluation LLM and evaluation embeddings. |
| `custom:overall_score` | At least one eligible, scored constituent metric. Use the existing equal-weight calculation. |

Support the ADR's Unitxt, Ragas, and custom evaluator families. Exclude document-hit metrics even if the input happens to contain keys. Make the embedding model optional in `RagasEvaluator`, instantiate the embedding adapter only when needed, and filter embedding-dependent metrics before calling Ragas. This covers the ADR's file-search example with an LLM alone.

For a valid answer in a passage-enabled run, treat skipped retrieval, an absent optional passage array, and an empty result as zero retrieved evidence. Assign **0** to each eligible passage-dependent metric on that row. Evaluate answer-dependent metrics normally. Merge these zeros into per-row scores **before** computing aggregate means, confidence intervals, overall scores, or ranking. Five rows with faithfulness 1 and five with no passages produce a mean of 0.5. A malformed mapped array or an evaluator failure gets its own diagnostic. Require valid answers and a finite objective on every benchmark row for a ranked pattern.

In row artifacts, omit `answer_contexts` when evidence is unavailable or retrieval was skipped, use `[]` for observed zero hits, and emit `[{"text": "..."}]` for returned passages. Replace the custom path's use of `zip(ev.contexts, ev.context_ids)` with direct serialization of passage text. The current zip would discard precisely the passages needed to explain a faithfulness score.

## 5. Integration with pipelines-components

| Produced by ai4rag | Added or persisted by pipelines-components |
| --- | --- |
| The pattern event contains `name`, `iteration`, `duration_seconds`, `max_combinations`, `template_id="custom_rag"`, `settings.request`, and `evaluation.metrics` with the objective flag on the matching evaluator/name pair. | Sort publishable events, assign `rank`, add `inference.runtime_spec`, and write the finished `pattern.json`. Copy the protocol, optional name, `connections.endpoint_secret_name`, and, for HTTP JSON, the validated mapping. |
| `settings.request` is the complete effective request before question injection. Responses runtime flags stay out of it. HTTP JSON retains its placeholder. | Use a custom artifact writer. The document writer assumes `store_binding`, inserts agentic settings, builds an indexing spec, and calls model binding. The custom inference spec references the existing endpoint and needs only the runtime spec. |
| The event supplies per-question results for a published pattern. The experiment also exposes the validated grouped space and results for every attempt, identifying the explicit baseline and its row results even when another warm-up candidate is published. | Persist `evaluation_results.json` for published patterns, plus the search space and attempt history for the run. Make the baseline's outcome and rows available for comparison. Log candidate outcomes to MLflow, rank published patterns in the leaderboard, and link their artifacts. |

Factor the common pattern metadata and objective marking out of `build_pattern_payload`. Give the custom path its own settings builder and widen the types accepted by `on_pattern_creation(payload, evaluation_results)` and `KFPEventHandler`. Update `experiment.results` after each attempt so the runner can persist partial rows and failure status even when the search ends early. Keep the two protocol classes behind the shared persisted ID and dispatch using `runtime_spec.protocol`. The existing document template registry maps one ID to one class and is also used to validate document search spaces.

Generate **one inference notebook per published pattern** from a shared `custom_rag_inference` template in pipelines-components. Its inputs are the adjacent `pattern.json`, the referenced Connection exposed to the workbench as `ENDPOINT_URL` and optional `API_KEY`, and a fresh question. Build the ai4rag template from the saved request, protocol, and optional mapping, call `generate`, and display the answer and ordered passages. Use a dedicated placeholder mapping in the notebook generator so rendering works with endpoint settings alone. Pin the same ai4rag release for replay. The generated artifact set needs only an inference notebook because the endpoint already owns its index.

For example, the replay cell can use the same code for a Responses pattern and a mapped HTTP JSON pattern. The workbench setup cell identifies which Connection to attach from `spec["connections"]["endpoint_secret_name"]`.

```python
spec = pattern["inference"]["runtime_spec"]
config = {"protocol": spec["protocol"], "request": pattern["settings"]["request"]}
if "mapping" in spec:
    config["mapping"] = spec["mapping"]

with create_endpoint_template(config, endpoint_url=endpoint_url, api_key=api_key) as template:
    result = template.generate(question)
```

## 6. Implementation order and acceptance

1. **Search space and validation.** Land the dictionary preparers, grouped report and restoration, pointer rules, and optimizer input type. Test the ADR's eight-candidate example, baseline-only, overlapping groups, typed numbers and booleans, decimal steps, escaped keys, arrays, protected fields, and immutable base requests.
2. **Templates.** Land the two clients, normalized result, and shared factory. Use mock transports for prefixed and versioned URLs, auth and no-auth, redirects, HTTP 200 enforcement, request isolation, intermediate and final messages, file-search ordering, skipped tools, web citations, and mapped HTTP passages. Verify that diagnostics redact provider bodies and credentials.
3. **Evaluation and orchestration.** Land custom benchmark loading, optional Ragas embeddings, eligibility, missing-evidence scoring, HPO, and event emission. In a mocked sweep with a publication limit of five, verify that more than five evaluations can start, the separate evaluation ceiling holds, and only the best warm-up candidate plus eligible GAM results are published. With a limit of one, exercise an explicit baseline placed last, duplicated by overrides, winning, losing, and failing. Verify it starts first, runs exactly once, and retains its outcome in every case. Cover singleton, tie, all-failed, the 10-row passage example, and an ineligible objective that causes zero endpoint calls.
4. **Artifacts and integration.** Compare ai4rag event payloads and rows against fixtures for both ADR pattern examples. Release ai4rag, then pin it in the new runner. In pipelines-components, finalize both artifacts, run the generated inference notebook for each against a mock endpoint, and compare its request, answer, and passages with the corresponding ai4rag trial. Verify leaderboard rank, MLflow artifact links, and the absence of indexing and deployment fields.

Run the existing document experiment, search-space, evaluator, and event-handler unit suites alongside the new cases. Apply the repository's formatting, lint, copyright, and 90% unit-coverage checks. A live smoke test against one compatible Responses deployment and one mapped HTTPS deployment validates the provider assumptions after the mocked contracts pass.
