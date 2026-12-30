# CRISP-T Version 3.1 Implementation Plan: Epistemic Provenance Layer

## Status

This document is an implementation plan. It does not authorize or describe completed implementation work.

Version 3.1 converts the Phase 2 EPL blueprint into a repository-specific increment for CRISP-T. It preserves existing corpus analysis while adding typed epistemic artifacts, auditable provenance, confidence assessment, human approval gates, and structured lineage queries.

This plan responds to [version-3-implementation-plan.md](version-3-implementation-plan.md) and [alignment.md](alignment.md). It includes repository findings from the current codebase and classifies each alignment issue as:

- **3.1 core**: included in the 3.1 deliverable.
- **3.1 partial**: an initial control or data foundation is included; complete behavior requires a later version.
- **Future**: intentionally out of scope because it requires a mature UI, multi-user infrastructure, external storage, or evidence not available in 3.1.

---

# 1. Version 3.1 Outcome

CRISP-T 3.1 should let a researcher move from existing outputs to an inspectable reasoning record:

```text
Corpus data
  -> existing CRISP-T analysis
  -> evidence bundles
  -> propositions and inferences
  -> human decisions
  -> theory paths
```

A saved corpus should contain enough information to answer:

1. What evidence supports an inference?
2. What assumptions and methods produced that evidence?
3. What contradicts or qualifies the inference?
4. Who proposed and who approved it?
5. How did its confidence change, and did the evidence change at the same time?
6. Which source artifacts are missing, stale, or invalid?

Version 3.1 will provide these answers through structured Python APIs, a focused `crisp-epl` CLI, MCP tools, and machine-readable graph exports. It will not deliver a complete interactive theory-building UI or a multi-user collaboration system.

---

# 2. Findings from the Current Repository

## 2.1 Existing strengths to reuse

The current repository already provides several EPL foundations:

- `Corpus` and `Document` are Pydantic models.
- `Corpus.metadata` stores analysis outputs and relationships.
- Corpus JSON is persisted through `ReadData.write_corpus_to_json` and restored through `ReadData.read_corpus_from_json`.
- Corpus saves already produce `corpus.json` and optionally `corpus_df.csv`.
- `Corpus.add_relationship` provides a minimal, user-defined relationship record.
- `CrispGraph` creates a NetworkX representation of documents, keywords, clusters, and DataFrame metadata.
- `corpuscli` (`crispt`) and the main `crisp` CLI already mutate and save a corpus.
- The MCP server has modular tool registration and corpus-aware tool handlers.
- NetworkX and Pydantic are existing dependencies.
- Tests cover corpus persistence, relationship metadata, graph generation, CLI behavior, and MCP structure.

## 2.2 Existing constraints

Version 3.1 must account for the following constraints:

- `Corpus.metadata` is an untyped dictionary. Existing analysis code writes many unrelated keys into it.
- Existing relationships contain only `first`, `second`, and `relation`; they have no provenance, actor, status, or validation.
- `CrispGraph` is an undirected analytical graph and requires keyword assignments.
- Existing graph serialization is stored under `corpus.metadata["graph"]` and is consumed by visualization code.
- MCP server state holds a single loaded corpus in memory.
- Corpus loading is directory-oriented and currently expects `corpus.json` plus `corpus_df.csv`.
- The web UI delegates most research operations to the CLI and has no artifact editor or theory graph view.
- YAML support is absent from project dependencies.
- No authentication, project membership, or multi-user authorization exists.

## 2.3 Architectural conclusion

The EPL must be additive. It must not reinterpret `Corpus.metadata["graph"]` or replace existing relationship records. Version 3.1 will introduce a typed `Corpus.epl` field and a separate directed lineage graph. Old `corpus.json` files will validate because `Corpus.epl` has a default value.

The current analytical graph remains responsible for documents, keywords, clusters, and numeric metadata. The EPL graph remains responsible for assumptions, evidence, propositions, inferences, alternatives, displays, decisions, and theory paths.

---

# 3. Scope and Non-Goals

## 3.1 In scope for version 3.1

- A backward-compatible Pydantic artifact model stored on `Corpus`.
- Explicit actor, provenance, source reference, evidence quality, and transformation records.
- Typed directed links with validated endpoints and relationship semantics.
- Append-only audit and confidence history.
- A transparent, configurable confidence heuristic.
- Human approval and rejection for protected transitions.
- Basic feedback-loop warnings and confidence-evidence divergence checks.
- A NetworkX `MultiDiGraph` adapter and structured lineage queries.
- JSON persistence plus YAML import/export.
- Progressive disclosure in Python, CLI, and MCP responses.
- A focused `crisp-epl` CLI and an MCP EPL tool module.
- Migration adapters for existing documents, metadata results, and legacy relationships.
- Unit, integration, persistence, migration, graph, and CLI/MCP tests.
- User documentation and migration guidance.

## 3.2 Partial in version 3.1

- Confidence calibration: 3.1 provides a deterministic heuristic and history, not a learned or externally validated calibration model.
- Evidence integrity checks: 3.1 validates references and optional hashes on demand; scheduled monitoring is deferred.
- Progressive disclosure: 3.1 provides summary, detail, and raw representations; interactive visual disclosure is deferred.
- Alerts: 3.1 produces validation warnings and status reports; push notifications and dashboards are deferred.
- Interaction monitoring: 3.1 detects simple event-sequence patterns; semantic detection of agreement, persuasion, or sycophancy is deferred.
- Joint displays: 3.1 stores and materializes typed evidence selectors; a drag-and-drop visual editor is deferred.
- Timeline support: 3.1 exposes chronological event and confidence data; a timeline visualization is deferred.
- Visualization: 3.1 exports JSON, GraphML, and GEXF; interactive browser rendering is deferred.
- Collaborative identity: 3.1 records a claimed human actor ID; authentication and authorization are deferred.
- Scalability: 3.1 targets thousands of artifacts in a single corpus; database persistence and distributed queries are deferred.

## 3.3 Out of scope and scheduled for future versions

- Interactive D3.js, Cytoscape.js, or similar graph visualization.
- Free-form natural-language query parsing.
- Confidence dashboards and historical researcher calibration studies.
- Adaptive disclosure based on user expertise or observed cognitive load.
- Multi-user branching, merge conflict resolution, comments, and concurrent editing.
- Project roles, ACLs, authenticated identity, or remote audit security.
- Neo4j or another graph database backend.
- RDF, JSON-LD, linked-data publication, and external qualitative-software importers.
- Semantic feedback-loop classification or autonomous intervention by an AI agent.
- Production cloud services, scheduled monitoring, notifications, or multi-project search.
- Automated evaluation that treats a confidence score as ground truth.

---

# 4. Integration Architecture

## 4.1 Proposed package

Add one cohesive package rather than scattering related logic across the repository:

```text
src/crisp_t/epl/
  __init__.py
  models.py
  refs.py
  registry.py
  serialization.py
  validation.py
  confidence.py
  decisions.py
  graph.py
  query.py
  monitoring.py
  migration.py
  cli.py
```

The package may split files further only when tests or model size justify it. Every operational class that mutates EPL data receives a `Corpus` in its constructor, consistent with the repository contribution guidance. Pure Pydantic value models and stateless parsing helpers are exempt from that rule.

## 4.2 Corpus integration

Extend `Corpus` with:

```python
epl: EpistemicState = Field(default_factory=EpistemicState)
```

This is the authoritative runtime location for EPL data. It gives existing code a typed model without overloading `metadata` and preserves validation of older corpus files. Existing writers already serialize Pydantic fields, so standard saves persist EPL data without a second persistence path.

The EPL model must not store direct Python references to documents, DataFrames, NetworkX graphs, or analyzers. It stores stable references and serialized values only.

## 4.3 Do not change existing graph behavior

Keep:

- `Corpus.metadata["graph"]`.
- `CrispGraph` and its current visualizer.
- Legacy relationships in `Corpus.metadata["relationships"]`.

Add:

- `Corpus.epl.links` for typed epistemic relationships.
- `EplGraph` for a directed, typed view of the EPL state.
- `crisp-epl graph-export` for EPL graph files.

A migration tool may copy legacy relationships into EPL links. It must never delete or rewrite the source relationship unless the user explicitly requests that operation.

---

# 5. Canonical Domain Model

## 5.1 Core value types

### Actor

```yaml
id: researcher-001
kind: human | ai | tool | system
name: Optional
model: Optional
version: Optional
```

An AI, tool, or system actor may propose or transform data. It cannot serve as the final responsible party and cannot approve a protected transition.

### ArtifactReference

A reference identifies an EPL artifact or an existing CRISP-T object without relying on object identity.

```yaml
namespace: corpus | epl | external
kind: document | dataframe_row | dataframe_column | metadata | artifact
identifier: doc-12
locator: "documents[doc-12]"
version: Optional
sha256: Optional
```

Examples:

- `corpus:document:doc-12`
- `corpus:dataframe-column:satisfaction`
- `corpus:metadata:clusters.2`
- `epl:artifact:INF-001`
- `external:doi:10.1234/example`

Reference parsing and resolution must be centralized in `refs.py`.

### ProvenanceRecord

```yaml
created_by:
  id: researcher-001
  kind: human
contributors: []
source_artifacts: []
extraction_method: string | null
transformation_operations: []
created_at: ISO-8601 UTC
timestamps: Optional compatibility data
```

Each transformation operation records:

- operation type;
- tool or method;
- version, when known;
- source references;
- output reference;
- actor;
- timestamp;
- parameters with sensitive values redacted.

### EvidenceQuality

Use structured observations before assigning a score.

```yaml
sample_size: integer | null
methodology_rigor: unknown | low | moderate | high
source_reliability: unknown | low | moderate | high
data_collection_quality: unknown | low | moderate | high
directness: unknown | indirect | supporting | direct
bias_notes: []
reviewed_by: human actor ID | null
```

The model must distinguish `unknown` from low quality. Missing assessment must not be converted silently into confidence.

## 5.2 BaseArtifact

All EPL artifacts inherit from `BaseArtifact` with discriminated Pydantic models:

```yaml
id: string
type: enum
title: string
summary: string
status: proposed | under_review | validated | active | rejected | deprecated
responsible_party: human actor ID
provenance: ProvenanceRecord
confidence: ConfidenceAssessment | null
confidence_history: []
tags: []
created_at: ISO-8601 UTC
updated_at: ISO-8601 UTC
version: integer
```

IDs use stable prefixes such as `ASSUMP`, `EV`, `CON`, `PROP`, `INF`, `ALT`, `JD`, `PATH`, `ACT`, and `DEC`. The registry enforces uniqueness across the corpus. Mutations increment the artifact version.

## 5.3 Artifact types

Version 3.1 includes the following objects from the blueprint:

| Artifact                 | Purpose                             | Additional fields                                                         |
| ------------------------ | ----------------------------------- | ------------------------------------------------------------------------- |
| `Assumption`             | Explicit premise used by reasoning  | statement, rationale, validation criteria, dependent artifact IDs         |
| `Construct`              | Concept or theoretical construct    | definition, indicators, related constructs                                |
| `EvidenceBundle`         | Bounded evidence collection         | references, inclusion rationale, exclusion rationale, quality assessments |
| `Proposition`            | Testable or contestable claim       | statement, scope, conditions                                              |
| `Inference`              | Interpretation drawn from evidence  | statement, supported_by, challenged_by, alternatives, confidence policy   |
| `AlternativeExplanation` | Plausible competing interpretation  | statement, evidence, testing strategy                                     |
| `JointDisplay`           | Executable comparison specification | question, evidence streams, meta-inference, materialization result        |
| `TheoryPath`             | Ordered or branched reasoning path  | artifact IDs, edge IDs, scope, status                                     |
| `AgentAction`            | Recorded AI or tool action          | actor, action type, inputs, outputs, policy result                        |
| `Decision`               | Human review outcome                | target, requested action, decision, rationale, alternatives considered    |

A generic `Finding` artifact may be added if migration proves that existing topic, cluster, sentiment, and model outputs cannot be represented cleanly by `EvidenceBundle` plus typed references. The migration spike in Work Package 1 should resolve this before schema finalization.

## 5.4 Link model

Each link is explicit and directed:

```yaml
id: LINK-001
source: ASSUMP-001
target: INF-001
type: SUPPORTS | CONTRADICTS | DERIVED_FROM | DEPENDS_ON | REFINES | CONSIDERS | MATERIALIZES
status: proposed | approved | rejected | deprecated
provenance: ProvenanceRecord
```

The policy layer validates source and target types. For example, a decision may approve an artifact, but an artifact cannot approve itself. Link validation must reject dangling references and unsupported self-links.

## 5.5 EpistemicState

`EpistemicState` contains:

```yaml
schema_version: "3.1"
revision: integer
artifacts: []
links: []
audit_events: []
policy: EpistemicPolicy
```

The revision increments after every accepted mutation and supports cache invalidation. The state owns no corpus copy. The corpus owns one state. Classes that operate on it accept the containing corpus.

---

# 6. Persistence, YAML, and Backward Compatibility

## 6.1 Storage rules

The existing `corpus.json` remains the canonical persisted representation for normal CRISP-T workflows. This avoids maintaining two authorities.

A saved project may also contain an editable YAML projection:

```text
project/
  corpus.json
  corpus_df.csv
  epl/
    assumptions/
      ASSUMP-001.yaml
    evidence/
      EV-001.yaml
    inferences/
      INF-001.yaml
    joint_displays/
      JD-001.yaml
    theory_paths/
      PATH-001.yaml
    links.yaml
    policy.yaml
```

`crisp-epl export-yaml` writes the projection. `crisp-epl import-yaml` validates all files, resolves conflicts, and updates `Corpus.epl` through the registry. YAML is never loaded silently during ordinary corpus initialization; a researcher chooses import explicitly and receives a change report.

## 6.2 YAML implementation

Add `ruamel.yaml` as a runtime dependency.

Requirements:

- Preserve stable key order.
- Parse one artifact per artifact file.
- Best-effort preserve comments when a serializer updates an existing YAML mapping.
- Reject unknown schema fields by default unless the file declares a later supported schema version.
- Prevent duplicate IDs across files.
- Report all validation errors in one batch.
- Use UTC ISO-8601 timestamps.
- Serialize enum values as stable strings.

A YAML schema migration may rewrite formatting and comments. The importer must explain that limitation rather than promise lossless comment preservation across versions.

## 6.3 Compatibility

Compatibility tests must cover:

- Loading a pre-3.1 corpus creates an empty EPL state.
- Saving and reloading a 3.1 corpus preserves all artifact history.
- Existing metadata and relationships remain unchanged.
- Existing graph generation remains unchanged after EPL artifacts are added.
- New corpus consumers tolerate unknown, additive EPL artifact tags where a safe default exists.

Do not require a destructive migration. All automated migration is opt-in and copy-producing.

---

# 7. Provenance and Evidence Validation

## 7.1 In-scope behavior

Every generated or modified EPL artifact records a provenance event. Analysis adapters create references to:

- source documents;
- DataFrame rows or columns used by a result;
- corpus metadata paths;
- source files, when known;
- prior EPL artifacts;
- external identifiers entered by the researcher.

The provenance record stores the extraction or analysis method and its version. For existing CRISP-T operations, adapters may identify the analyzer class or MCP/CLI tool name. If parameters or library versions are unavailable, the record marks them `unknown`; it must not invent them.

## 7.2 Integrity checks

`validate_epl` checks:

- duplicate artifact and link IDs;
- dangling references;
- unresolved corpus references;
- unsupported link pairs;
- missing responsible party;
- invalid approval transitions;
- missing evidence for non-proposed inferences;
- stale source hashes when hashes are available;
- cycles in relationship types that require acyclic paths.

Version 3.1 runs validation on explicit commands, imports, protected transitions, and saves. A periodic background watcher is future work because CRISP-T currently has no scheduler or daemon.

## 7.3 Migration from existing results

Provide explicit adapters:

- documents and document metadata;
- topic and cluster assignments;
- corpus analysis outputs in selected metadata keys;
- DataFrame columns and rows;
- current legacy relationships.

Adapters create `EvidenceBundle` objects and typed references. They should use deterministic IDs so repeated dry runs identify the same source. They must return a preview before writing. Automated semantic conversion of a cluster or numeric result into an inference is prohibited; that interpretation remains a human or explicitly proposed AI step.

---

# 8. Confidence and Uncertainty

## 8.1 Confidence data model

A `ConfidenceAssessment` records:

```yaml
label: low | moderate | high
score: number in [0, 1] | null
method: human | heuristic_v1 | imported
rationale: string
evidence_snapshot: string
contradiction_snapshot: string
assessed_by: Actor
assessed_at: ISO-8601 UTC
override: boolean
```

The score is diagnostic evidence support, not a posterior probability. JSON and CLI output must include that qualification.

## 8.2 Version 3.1 heuristic

For each supported inference, compute normalized inputs:

```text
support       = min(supporting_evidence_count / 3, 1)
diversity     = min(distinct_independent_source_types / 2, 1)
methods       = min(distinct_method_types / 2, 1)
quality       = mean(mapped quality values, unknown ignored)
directness    = mean(mapped directness values, unknown ignored)
contradiction = contradicting_links / (supporting_evidence_count + 1)
missingness   = references_without_quality / total_references
```

Use the default diagnostic score:

```text
raw = 0.30*support
    + 0.20*diversity
    + 0.15*methods
    + 0.15*quality
    + 0.10*directness
    - 0.30*contradiction
    - 0.10*missingness
```

Clamp `raw` to `[0, 1]`. Map values below `0.40` to `low`, values below `0.70` to `moderate`, and values at or above `0.70` to `high`.

When all quality or directness values are unknown, set the corresponding normalized component to `0` and add an `insufficient_assessment` warning. Do not report a `high` label when required quality or directness coverage is missing, even if the other components produce a score above the threshold.

Store weights and thresholds in `EpistemicPolicy` so a project can configure them. Version 3.1 documents the heuristic and warns when configuration differs from the defaults. It does not claim external statistical calibration.

## 8.3 Confidence rules

- A proposed inference may have no score.
- Validation or activation requires a confidence assessment or an explicit human rationale for omitting one.
- `high` confidence requires at least one linked `AlternativeExplanation` or an approved decision explaining why none is credible.
- An AI-generated assessment must retain the AI actor and remain a suggestion until a human decision accepts it or overrides it.
- A manual override includes a rationale and the heuristic result.
- Confidence is append-only. Updating confidence creates a new history entry.

## 8.4 Divergence monitoring

Version 3.1 emits a warning when:

- the confidence score rises by more than a configurable threshold without an evidence snapshot change;
- confidence is `high` while quality coverage is below policy;
- contradiction count rises while confidence does not decline or receive review;
- an AI repeatedly recommends higher confidence after human modification.

The monitor reports warnings and can block protected transitions. It does not automatically rewrite evidence or confidence. Learned recommendations and user calibration dashboards remain future work.

---

# 9. Human Agency and Decision Policy

## 9.1 Transition policy

The following transitions require a human `Decision`:

- `proposed -> validated` for assumptions.
- `proposed -> validated` or `active` for inferences.
- approval of a theory path.
- override of a heuristic confidence assessment.
- removal or deprecation of an artifact used by a validated inference.
- acceptance of an AI-generated evidence summary as evidence.
- import that would replace an existing artifact rather than create a copy.

The local interactive CLI collects the human actor ID and records the decision. The CLI treats this as a traceability claim, not authentication. MCP may request review and display pending decisions, but version 3.1 does not expose protected approval or rejection tools to an agent-accessible MCP session. Authentication and role enforcement are future work.

## 9.2 Review workflow

```text
Agent or human proposal
  -> validate schema and references
  -> policy checks
  -> pending Decision
  -> human approve or reject with rationale
  -> protected state transition
  -> audit event
```

A decision record stores the options considered, rationale, target version, and previous status. Approving an outdated target version fails and asks the reviewer to reload the current artifact.

## 9.3 Challenge and modification tools

Version 3.1 adds mechanisms to:

- propose an alternative;
- challenge an inference;
- reject an artifact or proposed link;
- supersede an artifact with a reason;
- deprecate an artifact without deleting history;
- record a human modification to an AI proposal.

Deletion is not available for 3.1 review workflows. Users may export or remove an entire corpus outside the EPL tool, but validated epistemic history is append-only.

## 9.4 Responsibility

Every active or validated artifact has a non-AI `responsible_party`. For single-user operation, the CLI reads `--actor` or `CRISP_T_ACTOR`. The MCP tool receives the actor explicitly in write operations. A missing actor produces an error for protected transitions.

Responsibility transfer creates a decision and audit event. Version 3.1 does not pretend that actor strings provide security; names can be changed by the local file owner.

---

# 10. Monitoring Recursive Feedback

## 10.1 Audit events

An `AuditEvent` records:

- event ID and timestamp;
- sequence number;
- actor;
- action;
- target artifact and version;
- linked evidence snapshot;
- confidence before and after;
- source request or parent action;
- result: accepted, rejected, blocked, or warning;
- human or AI input provenance.

The event log is append-only in 3.1. It is persisted with the corpus.

## 10.2 Deterministic pattern checks

The monitor checks only patterns that can be explained from structured events:

- repeated approval without evidence change;
- confidence increase without evidence fingerprint change;
- repeated proposal of the same inference after rejection;
- high-confidence inference without alternatives or approved explanation;
- support drawn from only one method or source type;
- an AI accepting repeated human changes without generating a counterexample;
- assumption drift measured as dependent active artifacts relying on a changed or deprecated assumption.

Warnings contain the triggering events, threshold, metric, and suggested review action. They must not claim that the pattern proves sycophancy, persuasion, or bias.

## 10.3 Interruption policy

Version 3.1 uses soft, enforceable gates:

- Protected transitions pause when a blocking monitor rule applies.
- A human may resolve the warning only through a decision with a rationale.
- A researcher may lower a non-blocking alert threshold through a policy edit that is itself audited.
- AI callers cannot clear their own blocking warning.

Semantic pattern analysis, automatic reset, conversational intervention, and cross-session researcher modeling remain future work.

## 10.4 Default thresholds

Initial policy values:

- confidence change without evidence: `0.10`;
- repeated unchanged approval cycles: `3`;
- repeated rejected proposal cycles: `2`;
- minimum methods for high confidence: `2`, unless a human decision explains the exception;
- minimum alternatives for high confidence: `1`;
- assumption drift alert: any active assumption with one or more newly affected validated artifacts, configurable per project.

These values are starting thresholds, not universal research norms. Projects can configure them and must preserve the prior policy in history.

---

# 11. Theoretical Lineage Graph

## 11.1 Graph adapter

`EplGraph` builds a NetworkX `MultiDiGraph` from `Corpus.epl`.

- Artifact nodes carry type, status, summary, confidence, and provenance references.
- Link edges carry relationship type, status, actor, and provenance.
- Rejected and deprecated links remain queryable but are excluded from default justification paths.
- Cycles are reported for `DEPENDS_ON` and `DERIVED_FROM`; support cycles are retained as explicit warnings unless the policy blocks them.

`EplGraph` accepts the corpus in its constructor. It rebuilds from serialized EPL state rather than persisting a mutable graph object in `Corpus`.

## 11.2 Structured query API

Version 3.1 supports deterministic queries:

- `why(artifact_id)`: active ancestors connected by support, derivation, and dependency paths;
- `evidence(artifact_id)`: reachable evidence bundles and source references;
- `assumptions(artifact_id)`: reachable validated and proposed assumptions;
- `contradictions(artifact_id)`: incoming and outgoing contradiction paths;
- `alternatives(artifact_id)`: linked competing explanations;
- `impact(artifact_id)`: descendants that depend on or derive from an artifact;
- `path(start_id, end_id)`: selected lineage paths with link types;
- `subgraph(artifact_id, depth, include_status)`: bounded exploration;
- `history(artifact_id)`: audit and confidence timeline.

Query results have a structured model with summary, nodes, links, warnings, and an omitted-item count. Summary is the default MCP and CLI response; `--detail` and `--raw` expose deeper levels.

Natural-language query parsing is out of scope. A later adapter may map user language to these stable query types.

## 11.3 Visualization exports

Support:

- node-link JSON for programmatic consumers;
- GraphML for common desktop graph tools;
- GEXF for Gephi-compatible workflows;
- a filtered subgraph export using query results.

Interactive browser visualization, timeline rendering, and image generation remain future versions. The existing Matplotlib graph visualizer remains unchanged.

## 11.4 Performance target

Version 3.1 targets up to 5,000 artifacts and 20,000 links in one in-memory corpus with acceptable local query performance. Add cached indexes inside a short-lived `EplRegistry`; rebuild them when the corpus EPL state version changes.

Create tests for:

- 1,000 and 5,000 artifact query performance;
- deep dependency chains without recursion failure;
- disconnected subgraphs;
- multi-edge relation types between the same nodes;
- invalid cycle detection.

Neo4j, pagination for a database, and distributed traversal are deferred.

---

# 12. Executable Joint Displays

## 12.1 Stored specification

A `JointDisplay` stores:

- research question;
- typed evidence streams such as qualitative, quantitative, or external;
- source selectors;
- comparison dimensions;
- desired output fields;
- optional meta-inference;
- responsible party and provenance.

The display should use references, not copied corpus excerpts, unless a snapshot is explicitly requested and recorded.

## 12.2 Safe materialization

Version 3.1 materializes a display into JSON and structured CLI output. Allowed selectors include:

- document ID;
- document metadata field;
- corpus metadata path;
- DataFrame row ID or column;
- existing EPL artifact;
- saved query result represented in corpus state.

Arbitrary Python, pandas query strings, or shell commands are not allowed inside YAML or JSON joint displays. The current CLI's exploratory query functions remain separate.

A materialized result includes source references and unresolved selectors. Missing evidence produces a visible warning rather than silent omission.

## 12.3 Progressive disclosure

Every artifact supports three representations:

- `summary`: title, status, confidence label, source counts, contradiction count, responsible party;
- `detail`: summary plus links, alternatives, evidence quality, decisions, and current provenance;
- `raw`: complete serialized artifact, audit slice, and transformation records.

CLI and MCP default to `summary`. The visual interface remains future work because the current UI is command-driven and does not expose an artifact data layer.

---

# 13. Public Python API

Expose stable services from `crisp_t.epl`:

```python
EplRegistry(corpus)
EplValidator(corpus)
ConfidenceService(corpus)
DecisionService(corpus)
EplGraph(corpus)
LineageQuery(corpus)
FeedbackMonitor(corpus)
YamlProjectSerializer(corpus)
LegacyMigrator(corpus)
```

All mutation goes through `EplRegistry`; direct list mutation is discouraged. Registry operations:

- `create`;
- `get`;
- `list`;
- `link`;
- `supersede`;
- `deprecate`;
- `history`;
- `save` semantics through the owning corpus;
- bulk import with transaction-like rollback in memory.

The registry validates each mutation and writes an audit event. Bulk import builds a new state and installs it only when the full validation succeeds. This prevents a partially migrated corpus from being saved by accident.

---

# 14. CLI Plan

## 14.1 Command

Add a separate `crisp-epl` Click group in `pyproject.toml` rather than adding many flags to the already broad `crispt` command:

```text
crisp-epl init
crisp-epl import-legacy
crisp-epl add
crisp-epl list
crisp-epl show
crisp-epl link
crisp-epl propose-inference
crisp-epl challenge-inference
crisp-epl approve
crisp-epl reject
crisp-epl supersede
crisp-epl validate
crisp-epl confidence
crisp-epl monitor
crisp-epl query
crisp-epl history
crisp-epl export-yaml
crisp-epl import-yaml
crisp-epl graph-export
```

All commands accept `--inp` and an output or save path consistent with existing CRISP-T conventions. Write operations require a `--save` path or an explicit in-place flag; the in-place flag must be confirmed in interactive mode.

## 14.2 Output

Machine-readable commands support `--format json|yaml|text`. Default output remains concise and readable.

Errors identify artifact ID, field, rule, and corrective action. Validation returns a nonzero exit code for errors and a distinct success code when only warnings exist.

---

# 15. MCP Plan

Add `src/crisp_t/mcp/tools/epl_tools.py` and register it in the existing tool aggregator.

## 15.1 Initial tools

- `propose_assumption`;
- `propose_inference`;
- `challenge_inference`;
- `create_evidence_bundle`;
- `generate_joint_display`;
- `trace_lineage`;
- `build_theory_path`;
- `detect_assumption_drift`;
- `assess_confidence`;
- `validate_epl`;
- `request_decision`.

Version 3.1 does not register `approve` or `reject` MCP tools. Those protected transitions require the interactive `crisp-epl approve` or `crisp-epl reject` workflow because MCP actor strings are not authenticated.

Each mutation tool:

- requires a loaded corpus;
- takes explicit actor provenance;
- returns the updated artifact and warnings;
- records an `AgentAction` when the actor is AI or tool-driven;
- cannot approve on behalf of a human;
- does not persist until `save_corpus` is called, matching current MCP behavior.

MCP resources may expose EPL artifact summaries after the initial tool release, but this is not required to meet version 3.1 acceptance tests.

---

# 16. Implementation Work Packages

## Work Package 1: Schema and registry

- Add Pydantic enums and value models.
- Add discriminated artifact models.
- Add `Corpus.epl` with a default state.
- Implement stable IDs, reference parsing, indexes, and registry mutations.
- Add audit and confidence event appends.
- Run a migration spike against representative current corpus metadata to decide whether a `Finding` artifact is necessary.

Exit criteria: old corpus tests pass; a corpus with all artifact types round-trips through JSON.

## Work Package 2: Validation, provenance, and migration

- Implement provenance and source-reference validation.
- Implement on-demand integrity checks.
- Add legacy relationship and analysis-output adapters.
- Add dry-run and batch rollback behavior.
- Define redaction rules for saved tool parameters.

Exit criteria: a real existing fixture can be migrated without modifying its legacy graph or relationships.

## Work Package 3: Confidence, decisions, and monitoring

- Implement the documented heuristic.
- Implement confidence snapshots and append-only history.
- Implement human decision transitions.
- Implement feedback and divergence rules.
- Enforce protected transition gates.

Exit criteria: an AI cannot validate a protected artifact, and confidence cannot rise beyond the configured evidence-change threshold without a warning and decision path.

## Work Package 4: Graph, query, and joint displays

- Build the NetworkX `MultiDiGraph` adapter.
- Implement structured query operations.
- Implement JSON, GraphML, and GEXF export.
- Implement safe joint-display materialization.
- Implement summary, detail, and raw output models.

Exit criteria: the four blueprint acceptance questions return structured, traceable answers on a representative corpus.

## Work Package 5: YAML projection

- Add `ruamel.yaml`.
- Implement export, import, deterministic formatting, and duplicate detection.
- Add conflict reporting and schema migration boundaries.
- Document which comments survive and which schema changes may normalize files.

Exit criteria: a user can edit an exported artifact, import it with a human decision when needed, save the corpus, and re-export without data loss.

## Work Package 6: CLI and MCP

- Add `crisp-epl` entry point and commands.
- Register EPL MCP tools.
- Add actor handling and machine-readable errors.
- Update prompts so agents propose and challenge but do not impersonate approval.

Exit criteria: CLI and MCP workflows create the same state and produce equivalent audit records.

## Work Package 7: Documentation and compatibility

- Update README, `notes/INSTRUCTION.md`, `docs/DEMO.md`, and `docs/MCP_SERVER.md`.
- Add an EPL data-model and workflow page under `docs/`.
- Document JSON/YAML authority, actor limitations, confidence semantics, and future scope.
- Add backward-compatibility and migration instructions.

Exit criteria: a user can follow a complete evidence-to-theory workflow without reading source code.

---

# 17. Testing Strategy

## 17.1 Unit tests

Add focused tests for:

- every Pydantic model and discriminated union;
- unknown quality and missing provenance handling;
- duplicate and invalid IDs;
- actor kind and responsibility rules;
- every protected status transition;
- stale decision targets;
- confidence formula and threshold boundaries;
- evidence fingerprint and divergence logic;
- monitor thresholds;
- YAML import and export;
- query semantics and path filtering;
- link type constraints.

## 17.2 Integration tests

- Load a legacy corpus, migrate it, save it, and reload it.
- Verify legacy metadata, relationships, and `CrispGraph` output remain unchanged.
- Create an inference through Python, approve it, and query lineage.
- Create the same workflow through CLI and MCP and compare semantic state.
- Modify YAML, import it, and verify audit records.
- Ensure rejected and deprecated links remain visible to history but are excluded from default `why` queries.
- Materialize a joint display with qualitative, quantitative, and missing evidence.

## 17.3 Nonfunctional tests

- serialization round-trip for at least 5,000 artifacts;
- lineage query at the same scale;
- malformed YAML produces a complete, safe error report;
- no secrets or unrestricted tool parameters appear in exported provenance;
- direct graph rendering remains unaffected.

## 17.4 Acceptance tests

Version 3.1 is complete when a test corpus can answer, with source references and audit records:

- Why do we believe `INF-001`?
- What evidence supports `INF-001`?
- What challenges `INF-001`?
- Which assumptions does `INF-001` depend on?
- Which human approved `INF-001`, and under what rationale?
- What changed between confidence assessments?
- Which references became invalid or stale?
- Which warnings block or qualify activation?

---

# 18. Alignment Disposition

## DP1: Evidential justification

| Alignment item                          | Version 3.1 disposition | Delivery                                                                                         |
| --------------------------------------- | ----------------------- | ------------------------------------------------------------------------------------------------ |
| Gap 1.1: extraction method tracking     | **3.1 core**            | Provenance includes `extraction_method` and structured transformation operations.                |
| Gap 1.2: evidence quality metadata      | **3.1 core**            | `EvidenceQuality` records sample size, rigor, reliability, directness, bias notes, and reviewer. |
| Gap 1.3: evidence verification workflow | **3.1 partial**         | On-demand reference and hash validation; scheduled verification is deferred.                     |

## DP2: Calibrated uncertainty

| Alignment item                            | Version 3.1 disposition | Delivery                                                                                                                   |
| ----------------------------------------- | ----------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| Gap 2.1: confidence calibration algorithm | **3.1 core, bounded**   | Transparent diagnostic heuristic, versioned weights, thresholds, and manual override. No claim of statistical calibration. |
| Gap 2.2: uncertainty expression           | **3.1 core**            | Confidence records, unknown states, warning output, rationale, and alternative-explanation requirements.                   |
| Gap 2.3: calibration feedback             | **Future 3.3+**         | Historical dashboard and researcher accuracy study require longitudinal UI and evaluation data.                            |
| Gap 2.4: confidence evolution triggers    | **3.1 core**            | Evidence fingerprint comparison, append-only history, and explicit decision events.                                        |

## DP3: Cognitive load

| Alignment item                  | Version 3.1 disposition            | Delivery                                                                                                        |
| ------------------------------- | ---------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| Gap 3.1: progressive disclosure | **3.1 partial**                    | Summary, detail, and raw models in Python, CLI, and MCP. Interactive drill-down is future.                      |
| Gap 3.2: evidence highlighting  | **3.1 partial**                    | Stable reference locators and inline source counts; visual highlighting is future UI work.                      |
| Gap 3.3: calibration alerts     | **3.1 partial**                    | Structured CLI/MCP warnings and blocking policy reports. Notifications and dashboards are future.               |
| Gap 3.4: cognitive load metrics | **3.1 partial, future completion** | Audit response sizes and disclosure-level use where available; user studies and adaptive disclosure are future. |

## DP4: Human agency

| Alignment item                             | Version 3.1 disposition | Delivery                                                                                   |
| ------------------------------------------ | ----------------------- | ------------------------------------------------------------------------------------------ |
| Gap 4.1: human-in-the-loop decision points | **3.1 core**            | Decision service, protected transitions, actor checks, and recorded alternatives.          |
| Gap 4.2: operational challenge mechanisms  | **3.1 core**            | Challenge, reject, supersede, and deprecate operations with reasons.                       |
| Gap 4.3: assumption validation workflow    | **3.1 core**            | Assumption lifecycle, validation gate, dependency impact, and drift reports.               |
| Gap 4.4: responsibility attribution        | **3.1 partial**         | Required human actor strings and transfer history; authenticated accountability is future. |

## DP5: Feedback loops

| Alignment item                        | Version 3.1 disposition | Delivery                                                                                                  |
| ------------------------------------- | ----------------------- | --------------------------------------------------------------------------------------------------------- |
| Gap 5.1: interaction pattern analysis | **3.1 partial**         | Deterministic event patterns and evidence snapshots. Semantic conversational analysis is future.          |
| Gap 5.2: calibration alerts           | **3.1 core**            | Confidence-evidence divergence warnings and protected transition gates.                                   |
| Gap 5.3: diversity promotion          | **3.1 core, bounded**   | Method/source diversity metrics, contradiction visibility, and required alternatives for high confidence. |
| Gap 5.4: interruption strategies      | **3.1 partial**         | Soft review gates and human-only resolution. Autonomous agent intervention is future.                     |
| Gap 5.5: thresholds                   | **3.1 core**            | Versioned project policy with default and configurable thresholds.                                        |

## DP6: Theory lineage

| Alignment item                   | Version 3.1 disposition | Delivery                                                                                 |
| -------------------------------- | ----------------------- | ---------------------------------------------------------------------------------------- |
| Gap 6.1: visualization interface | **Future 3.2+**         | 3.1 supplies graph exports and structured subgraphs; browser graph UI is out of scope.   |
| Gap 6.2: query language/API      | **3.1 partial**         | Stable structured API, CLI, and MCP query. Free-form natural-language parsing is future. |
| Gap 6.3: evolution visualization | **3.1 partial**         | Chronological audit and confidence query results; visual timeline is future.             |
| Gap 6.4: collaboration           | **Future 3.4+**         | Requires authenticated multi-user state, branching, and conflict resolution.             |

## Cross-cutting gaps

| Alignment item                   | Version 3.1 disposition            | Delivery                                                                                         |
| -------------------------------- | ---------------------------------- | ------------------------------------------------------------------------------------------------ |
| X.1: performance and scalability | **3.1 core, bounded**              | In-memory indexes, query benchmarks, and a 5,000-artifact target. Database scaling is future.    |
| X.2: testing and validation      | **3.1 core**                       | Unit, integration, migration, graph, persistence, CLI, and MCP acceptance tests.                 |
| X.3: security and access control | **3.1 partial; major work future** | Redaction and safe selector rules now. ACLs, anonymity, remote audit, and encryption are future. |
| X.4: interoperability            | **3.1 partial**                    | JSON, YAML, GraphML, and GEXF. RDF/JSON-LD and third-party importers are future.                 |

---

# 19. Future Roadmap

## Version 3.2: Interactive lineage

- Web-based directed graph with filtering and path highlighting.
- Visual confidence and contradiction indicators.
- Joint-display editor and inline evidence previews.
- Timeline of artifact and confidence evolution.
- Saved and shareable graph views.

## Version 3.3: Calibration and monitoring

- Researcher confidence calibration dashboard.
- Longitudinal confidence-versus-evidence metrics.
- Opt-in event analytics for time-to-verification and disclosure usage.
- Stronger semantic pattern detection with human-reviewed alerts.
- Scheduled integrity checks for imported evidence.

## Version 3.4: Collaboration and accountability

- Authenticated identities and project roles.
- Multi-user artifact assignment and responsibility transfer.
- Branching and merge workflows.
- Artifact discussion and change requests.
- Permissions, anonymized exports, and stronger audit security.

## Version 4.0: Data-scale and interoperability

- Persistent graph-database adapter.
- JSON-LD/RDF export and vocabulary mapping.
- Standardized external-tool importers.
- Multi-project lineage queries.
- Externally validated confidence and calibration research.

These future items are intentionally absent from 3.1 acceptance criteria. They may depend on evidence gathered from 3.1 usage and tests.

---

# 20. Risks and Decisions to Preserve

## 20.1 Risk: the model may imply false precision

Mitigation: label confidence as heuristic evidence support, expose component scores, show unknown quality, and require rationale for overrides and high-confidence activation.

## 20.2 Risk: typed provenance may duplicate current metadata

Mitigation: store references and snapshots, not automatic copies of all output data. Migration creates only explicitly selected evidence bundles.

## 20.3 Risk: dual JSON/YAML state may diverge

Mitigation: define `corpus.json` as runtime authority, make YAML import explicit, show conflict reports, and reject silent overwrite.

## 20.4 Risk: AI tools may simulate human approval

Mitigation: separate proposal and decision APIs, distinguish actor kinds, reject AI approvals, and record that actor IDs are claims until authentication exists.

## 20.5 Risk: a new graph may confuse users with the existing graph

Mitigation: keep names, storage paths, and commands distinct: `CrispGraph` remains the analytical graph; `EplGraph` is the theoretical lineage graph.

## 20.6 Risk: too many features delay a reliable foundation

Mitigation: 3.1 stops at typed artifacts, governance, audit, structured queries, YAML/JSON persistence, and simple exports. Interactive collaboration and semantic monitoring stay out of scope.

---

# 21. Final Definition of Done

Version 3.1 is implementation-ready when the above work can produce a saved corpus in which:

- legacy CRISP-T analysis still works unchanged;
- an inference links to typed evidence, assumptions, alternatives, and provenance;
- confidence has a transparent assessment and complete history;
- an AI can propose and challenge but cannot approve protected transitions;
- a human decision is attributable and version-aware, and protected transitions enter through the interactive CLI rather than an agent-accessible MCP approval tool;
- lineage queries separate support, contradiction, dependency, and history;
- warnings reveal unsupported confidence changes and low-diversity evidence;
- JSON and YAML can be exchanged without losing EPL data;
- existing relationships and graphs remain valid;
- a CLI or MCP workflow yields the same persistent audit trail as the Python API;
- tests and documentation demonstrate the full evidence-to-theory path.

Implementation should proceed only in the staged work packages above, with each exit criterion validated before expanding scope.
