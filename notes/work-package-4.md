# Work Package 4: Graph, Query, and Joint Displays

## Status

Implemented in the version 3.1 repository increment.

This work package adds a directed EPL lineage graph, structured lineage queries, progressive artifact representations, graph exports, and safe joint-display materialization.

## Delivered

- Added `src/crisp_t/epl/graph.py`:
  - `EplGraph`;
  - NetworkX `MultiDiGraph` construction;
  - artifact and link node/edge attributes;
  - JSON node-link export;
  - GraphML export;
  - GEXF export.
- Added `src/crisp_t/epl/query.py`:
  - `LineageQuery`;
  - `LineageResult`;
  - `why`, `evidence`, `assumptions`, `contradictions`, `alternatives`, `impact`, `path`, `subgraph`, and `history` queries;
  - summary, detail, and raw artifact representations.
- Added `src/crisp_t/epl/joint_display.py`:
  - `JointDisplayService`;
  - `JointDisplayResult`;
  - safe materialization for document, DataFrame column/row, corpus metadata, and EPL artifact selectors.
- Exported the WP4 public API from `src/crisp_t/epl/__init__.py`.
- Added `tests/test_epl_wp4.py`.

## Graph Adapter

`EplGraph` rebuilds a `networkx.MultiDiGraph` from `Corpus.epl`. It does not persist the graph on the corpus.

- Artifact nodes include type, status, summary, confidence, and responsible party.
- Link edges include relationship type, status, and provenance JSON.
- Rejected and deprecated links are excluded by the default graph status filter.
- Graph exports use the same approved/proposed default status set unless a caller supplies an include-status set.

This graph is separate from `CrispGraph`, `Corpus.metadata["graph"]`, and the existing analytical graph visualizer.

## Query Semantics

`LineageQuery` returns deterministic, structured results containing:

- A summary string;
- Sorted node IDs;
- Sorted link IDs;
- Warnings;
- An omitted-item count.

Default lineage traversal uses approved or proposed links and excludes rejected/deprecated links.

Implemented queries:

- `why`: support, derivation, and dependency ancestors;
- `evidence`: reachable evidence bundles and source-bearing artifacts;
- `assumptions`: reachable assumptions;
- `contradictions`: incoming contradiction links;
- `alternatives`: linked alternative explanations;
- `impact`: descendants reached through support, derivation, and dependency links;
- `path`: shortest lineage paths through the directed graph;
- `subgraph`: bounded ancestor exploration;
- `history`: artifact and confidence/audit event-facing identifiers.

## Progressive Disclosure

`artifact_representation` supports:

- `summary`: stable identity, status, confidence, source count, contradiction count, and responsible party;
- `detail`: complete serialized artifact plus linked EPL edges;
- `raw`: complete artifact, related audit events, and confidence history.

These representations provide a data-level foundation for CLI and MCP progressive disclosure.

## Graph Exports

WP4 supports:

- node-link JSON;
- GraphML through NetworkX;
- GEXF through NetworkX.

Graph node attributes are normalized to GraphML/GEXF-compatible primitive values. Unknown confidence is exported as `"unknown"` rather than `None`.

## Joint Displays

`JointDisplayService.materialize` accepts only a fixed selector allowlist:

- `document`;
- `dataframe_column`;
- `dataframe_row`;
- `corpus_metadata`;
- `epl_artifact`.

It reports unresolved selectors and does not execute arbitrary Python or pandas expressions. Unsafe stream types are recorded as unresolved and produce a warning.

Materialization is stored on `JointDisplay.materialization_result` but remains a snapshot-like result. Source references remain the authoritative display specification.

## Assumptions Verified

- `Corpus.epl` remains the runtime authority; no mutable NetworkX graph is stored in the corpus.
- Existing `CrispGraph` and `metadata["graph"]` behavior remain unchanged.
- Rejected and deprecated links remain in EPL history but are excluded from default justification traversal.
- Query and subgraph node/link lists are sorted for deterministic output.
- Graph exports contain no direct Python object values except serialized strings and primitives.
- Joint displays do not accept arbitrary query strings or shell commands.
- Missing evidence produces unresolved selectors instead of silent omission.

## Assumptions Deferred

- Interactive browser graph rendering is deferred.
- Timeline visualization is deferred.
- Free-form natural-language queries are deferred.
- Filtered subgraphs are bounded in memory and do not use database pagination.
- Graph query performance is implemented but not yet benchmarked at the 5,000-artifact target.
- Deep cycle handling is validation responsibility, not a graph layout algorithm.
- Joint-display materialization supports only stable selectors; visual drag-and-drop editing is deferred.

## Verification

Combined WP1-WP4 compatibility run:

```text
uv run pytest tests/test_epl.py tests/test_epl_wp2.py tests/test_epl_wp3.py tests/test_epl_wp4.py tests/model/test_corpus.py tests/test_read_corpus_json.py -o addopts='' -q
```

Result: `43 passed`.

The focused WP4 export test also passed after normalizing unknown graph confidence values for GraphML and GEXF.

## Exit-Criteria Assessment

- A directed NetworkX EPL graph: implemented.
- Structured lineage queries: implemented.
- JSON, GraphML, and GEXF exports: implemented.
- Safe joint-display materialization: implemented.
- Summary/detail/raw artifact representations: implemented.
- Rejected/deprecated link filtering: implemented for default graph and why traversal.
- Existing analytical graph behavior unchanged: no `CrispGraph` or metadata graph code was modified.

## Remaining Work

Work Package 4 does not implement:

- the `crisp-epl` CLI;
- MCP EPL tools;
- YAML projection/import;
- interactive graph UI;
- timeline rendering;
- 5,000-artifact performance benchmarks;
- natural-language query parsing.
