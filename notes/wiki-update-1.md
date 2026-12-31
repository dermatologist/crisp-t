# Plan: Complete CRISP-T Wiki Update for Version 3.1

## Status

This is an implementation plan only. It does not edit the wiki or repository documentation. It defines how an agent should replace or revise every page in the existing CRISP-T wiki so it reflects version 3.1 and the implemented Epistemic Provenance Layer (EPL).

## Objective

Update the wiki from a v2.0 command and triangulation handbook into a version 3.1 mixed-data sense-making guide where:

- existing CRISP-T analysis remains valid;
- evidence, assumptions, methods, propositions, inferences, alternatives, decisions, confidence, and theory paths are first-class artifacts;
- cross-modal analysis is described as epistemic integration, not simply side-by-side validation;
- AI tools may propose and challenge but cannot approve protected transitions;
- human decisions, provenance, audit history, and lineage are visible and persistent;
- JSON, YAML, CLI, MCP, graph exports, and Python APIs have clear roles.

The wiki must not imply that version 3.1 has interactive browser lineage, authenticated multi-user collaboration, adaptive AI monitoring, or a graph database. Those features remain explicitly future work.

## Existing Wiki Inventory

The following pages were read from the local clone of `https://github.com/dermatologist/crisp-t.wiki.git`:

1. `Home.md`
2. `Getting-Started.md`
3. `Steps.md`
4. `Data-Import-Commands.md`
5. `Data-Linking-Commands.md`
6. `Data-Filtering-Commands.md`
7. `Corpus-Manipulation-Commands.md`
8. `Data-Analysis-Commands.md`
9. `Machine-Learning-Commands.md`
10. `Semantic-Search-Commands.md`
11. `Cross-Modal-analysis.md`
12. `Visualization-Commands.md`
13. `Examples-and-Workflows.md`
14. `Examples.md`
15. `Utilities-and-Troubleshooting.md`
16. `Collaborative-Sense-making-with-AI-(MCP-Server).md`
17. `Human-Sense-making-and-triangulation.md`
18. `Qualitative-Research-Philosophy.md`
19. `Method-Selection-Guide.md`
20. `Glossary.md`
21. `NLP-based-techniques.md`
22. `Summarization-techniques.md`
23. `Latent-Dirichlet-Allocation.md`
24. `Predictive-Methods.md`
25. `Regression.md`
26. `DecisionTrees.md`
27. `Topological-Data-Analysis.md`
28. `Clustering.md`
29. `Semantic-filtering.md`
30. `Visualization.md`
31. `Future-Plan.md`
32. `What’s-Brewing:-Agent-Harness.md`
33. `Smishing-dataset.md`
34. `COVID19-Tweets.md`
35. `Covid-narratives.md`
36. `For-Review.md`
37. `Clustering.md` and other duplicate inventory references must be resolved from the cloned git files rather than by page title assumptions.

Additional long-lived GitHub wiki paths visible on the Home page include `DecisionTrees`, `Examples`, `For-Review`, and a second naming variant for collaborative sense-making. The editor must preserve useful legacy URLs or add redirect-style Home links so old bookmarks do not become orphaned.

## Core Terminology for the Updated Wiki

Every new or rewritten page should use the following vocabulary consistently.

### Existing analytical layer

- Corpus
- Document
- DataFrame
- metadata
- legacy relationship
- `CrispGraph`
- text analysis
- numeric analysis
- cross-modal analysis

### EPL layer

- `EpistemicState`
- `Assumption`
- `Construct`
- `Proposition`
- `Inference`
- `AlternativeExplanation`
- `EvidenceBundle`
- `JointDisplay`
- `TheoryPath`
- `AgentAction`
- `Decision`
- `EpistemicLink`
- `ProvenanceRecord`
- `EvidenceQuality`
- `ConfidenceAssessment`
- `AuditEvent`

### Integration statuses

Mixed-data analysis should classify the relation between evidence streams as one or more of:

- convergence;
- complementarity;
- expansion;
- explanation;
- development;
- sampling;
- contradiction;
- unresolved.

“Triangulation” may remain as a historical or general term, but it must no longer mean only “check whether methods agree.” It should mean structured comparison of evidence, interpretation, alternatives, and theory.

### Scope distinctions

The wiki must distinguish:

- legacy relationships versus EPL typed links;
- analytical graphs versus EPL lineage graphs;
- corpus metadata versus EPL provenance;
- candidate computational outputs versus human-accepted interpretations;
- MCP proposal versus human decision;
- heuristic confidence versus probability or truth;
- evidence snapshot versus confidence history;
- JSON authority versus YAML projection;
- `--inp`/`--out` corpus workflows versus `crisp-epl` projections.

## Proposed Wiki Structure

Retain useful command pages, but reorganize the Home page around the version 3.1 reasoning lifecycle.

### 1. Home

Replace v2.0 overview text with:

- CRISP-T purpose;
- version 3.1 “data -> existing analysis -> evidence -> inference -> decision -> theory” path;
- existing analytical features retained from v2;
- new EPL, lineage, confidence, YAML, CLI, MCP, and joint-display capabilities;
- links to setup, workflow, EPL, CLI/MCP, command reference, examples, and troubleshooting;
- clear statement that EPL is additive and does not replace the corpus or `CrispGraph`.

### 2. Getting Started

Expand installation to include:

- Python 3.11+;
- `pip` or `uv` installation;
- ML extras;
- XGBoost extras;
- `crisp-epl` entry point;
- `ruamel.yaml` as a runtime dependency;
- workspace convention;
- preservation of `workspace/corpus/`;
- first corpus, first evidence bundle, first inference, and first validation commands.

Include a short “v2 user” upgrade section:

- old corpus JSON remains valid;
- `Corpus.epl` defaults to an empty state;
- existing documents, DataFrame, metadata, relationships, and graphs remain;
- migration is opt-in and copy-producing;
- migration scope defaults to no documents, metadata, relationships, DataFrame columns, or DataFrame rows;
- each migration source class requires explicit selection;
- YAML is not silently loaded.

### 3. Version 3 Sense-Making Workflow

Create or replace `Steps.md` with a complete EPL workflow:

Before consequential changes, include an explicit human confirmation checkpoint. Proposal, migration preview, confidence assessment, joint-display materialization, graph export, and graph rendering do not replace human review.

1. Establish research question and methodology.
2. Confirm text, numeric, units, cases, linkage, missingness, and integration purpose.
3. Import and verify the legacy corpus.
4. Create bounded evidence bundles.
5. Propose assumptions and propositions.
6. Create a typed inference.
7. Challenge with alternatives and contradictions.
8. Materialize a joint display.
9. Assess confidence and inspect quality unknowns.
10. Request human review.
11. Validate artifact versions and protected transitions.
12. Trace why/evidence/assumptions/contradictions/alternatives/impact/history.
13. Approve or reject through `crisp-epl`.
14. Export theory paths and graph representations.

Keep the old high-level steps as a “computational evidence production” subsection, not the primary workflow.

### 4. Epistemic Provenance Layer

Create a new page, `Epistemic-Provenance-Layer.md`, covering:

- runtime location `Corpus.epl`;
- why metadata and relationships are not overloaded;
- artifact types and fields;
- actor kinds and responsible parties;
- provenance and source references;
- evidence quality;
- confidence history;
- audit events;
- artifact and link IDs;
- version increments and status transitions;
- JSON authority and YAML projection.

Also document the non-goals: authentication, ACLs, remote audit security, a database backend, and collaborative editing.

### 5. Artifacts and Canonical Model

Create or merge `Artifact-Model.md` with:

- `BaseArtifact` fields;
- all artifact types;
- stable ID prefixes;
- `ArtifactReference` namespace/kind/identifier/locator/version/hash semantics;
- typed directed links and link statuses;
- endpoint validation and cycle rules;
- `EpistemicState.schema_version`, revision, artifacts, links, audit events, policy.

Use tables rather than repeating YAML in every example.

### 6. Evidence, Provenance, and Migration

Create `Evidence-and-Migration.md` or rewrite `Human-Sense-making-and-triangulation.md` around:

- source documents;
- DataFrame rows and columns;
- metadata paths;
- source files;
- prior EPL artifacts;
- external identifiers;
- deterministic migration IDs;
- preview and rollback;
- legacy relationship preservation;
- no automatic conversion of clusters/topics/models into qualitative inferences;
- migration defaults migrate nothing; documents, metadata, relationships, DataFrame columns, and DataFrame rows require explicit opt-in;
- migrated objects remain source candidates with unknown quality until reviewed.
- redaction of sensitive transformation parameters;
- stale and unresolved reference checks.

### 7. Mixed-Data Integration and Joint Displays

Create `Joint-Displays-and-Mixed-Data-Integration.md`:

- integration design is not a list of methods;
- define the integration question first;
- distinguish the mixed-method design: qualitatively driven, quantitatively driven, concurrent, embedded, or multiphase;
- classify relation as convergence, complementarity, expansion, explanation, development, sampling, contradiction, or unresolved;
- joint-display fields and evidence streams;
- stable stream IDs and human-readable labels;
- units, datatypes, join keys, aggregation, and source references;
- resolved, partial, unresolved, stale, and unsupported stream status;
- row-preserving keyed previews and aggregate summaries instead of unlabeled raw arrays;
- bounded human-readable summaries and keyed previews instead of raw arrays;
- safe selector types;
- missing evidence behavior;
- meta-inference and proposed integration status as records, not unchecked prose summaries;
- explicit human confirmation before an integration status is presented as human-reviewed.

Update `Cross-Modal-analysis.md` to retain cross-modal commands and add an EPL interpretation step. The old page must not imply that predictive performance alone validates qualitative findings.

### 8. Confidence and Uncertainty

Create `Confidence-and-Uncertainty.md` with:

- label, score, method, rationale, snapshots, assessor, timestamp, override;
- heuristic-v1 components;
- normalized support, diversity, methods, quality, directness, contradiction, missingness;
- low/moderate/high thresholds;
- unknown quality versus low quality;
- append-only history;
- AI assessments remain proposals;
- manual overrides require rationale;
- confidence-evidence divergence warnings;
- no claim of posterior probability or external calibration.

Link this page from Regression, Decision Trees, Clustering, TDA, NLP, and Predictive Methods.

### 9. Human Decisions and Governance

Create `Human-Agency-and-Decisions.md`:

- protected transitions;
- assumptions, inference, theory path, deprecation, import replacement, and confidence override rules;
- human-only CLI approve/reject commands;
- target version checks;
- rationale and alternatives;
- responsibility and responsibility transfer;
- MCP request decision versus MCP approval.

Do not document MCP `approve` or `reject` tools as available.

### 10. Monitoring and Feedback Loops

Create `Monitoring-and-Feedback-Loops.md` for:

- audit events;
- confidence-evidence divergence;
- repeated approval or rejection patterns;
- high confidence without alternatives;
- support from one source or method;
- assumption drift;
- soft and blocking warnings;
- warning resolution through human decision;
- bounded, deterministic monitoring in version 3.1;
- no semantic accusation of sycophancy or persuasion.

### 11. Lineage and Theory Graph

Create `Lineage-and-Theory-Paths.md`:

- `EplGraph` uses `NetworkX.MultiDiGraph`;
- nodes and edges carry EPL attributes;
- rejected/deprecated links stay visible to history but leave default justification paths;
- why/evidence/assumptions/contradictions/alternatives/impact/path/subgraph/history queries;
- JSON, GraphML, GEXF exports;
- direct `crispviz --graph` rendering of exported JSON, GraphML, or GEXF graph files;
- GraphML/GEXF/JSON graph-file input uses `--inp <file>`, not a corpus directory;
- node summaries and typed relation labels in the PNG visualization;
- no current interactive browser EPL lineage UI;
- performance targets and cycle behavior.

Update `Visualization-Commands.md` and `Visualization.md` to distinguish `crispviz` analytical graphs from `crisp-epl graph-export` EPL lineage graphs.

### 12. JSON and YAML

Create `JSON-YAML-and-Persistence.md`:

- `corpus.json` as canonical runtime authority;
- `corpus_df.csv` as DataFrame persistence;
- `epl/` projection layout;
- `ruamel.yaml` round-trip behavior;
- stable key order and UTC timestamps;
- duplicate/unknown field/schema checks;
- conflict reports and explicit replacement;
- comment preservation is best effort;
- import does not silently overwrite;
- save/reload compatibility.

This page should also explain when YAML is appropriate for editing and when JSON is appropriate for agents and exports.

### 13. EPL CLI Reference

Create `Epistemic-CLI-Commands.md` or add a major section to a command reference.

Document the actual entry point:

```bash
crisp-epl --inp ./corpus --format json <command>
```

Commands to document:

- `init`
- `import-legacy`
- `add`
- `list`
- `show`
- `link`
- `propose-inference`
- `challenge-inference`
- `approve`
- `reject`
- `supersede`
- `validate`
- `confidence`
- `monitor`
- `query`
- `history`
- `export-yaml`
- `import-yaml`
- `graph-export`

For every command:

- purpose;
- required actor;
- input/output format;
- save behavior;
- protected transition behavior;
- exit behavior;
- representative example;
- corresponding Python/MCP operation where applicable.

Avoid documenting `crisp-epl` suboptions under the wrong option position. The group has `--inp` and `--format` before the subcommand.

### 14. EPL MCP Reference

Rewrite `Collaborative-Sense-making-with-AI-(MCP-Server).md` so it is an implementation-oriented v3 page.

Document actual MCP tools:

- `propose_assumption`
- `propose_inference`
- `challenge_inference`
- `create_evidence_bundle`
- `generate_joint_display`
- `trace_lineage`
- `build_theory_path`
- `detect_assumption_drift`
- `migrate_legacy`
- `assess_confidence`
- `validate_epl`
- `request_decision`

Explicitly document that:

- MCP mutations require explicit actor provenance;
- MCP proposals are not human approvals;
- MCP capabilities must be presented through both CRISP-T MCP tools and the shared `.agents/skills/crisp-cli/epistemic-sensemaking.md` sense-making reference; the MCP skill must include that reference and use the same confirmation gates;
- MCP has no `approve` or `reject` tool;
- `migrate_legacy` is preview by default and apply requires explicit migration scope confirmation;
- `request_decision` creates pending human review and performs no approval or rejection;
- migration preview, joint-display interpretation, theory-path completion, graph publication, and protected transitions require explicit human confirmation;
- MCP mutations remain in memory until `save_corpus` is called;
- migration apply and YAML replacement require explicit human scope or conflict confirmation;
- a human decision is made interactively through `crisp-epl`.

Retain existing MCP tool categories, but separate old analysis tools from EPL tools.

### 15. Python API

Create `Python-API-EPL.md` documenting:

- `EplRegistry(corpus)`;
- `EplValidator(corpus)`;
- `ConfidenceService(corpus)`;
- `DecisionService(corpus)`;
- `EplGraph(corpus)`;
- `LineageQuery(corpus)`;
- `FeedbackMonitor(corpus)`;
- `YamlProjectSerializer(corpus)`;
- `LegacyMigrator(corpus)`.

Explain that operational classes receive the corpus and mutations should go through `EplRegistry`, with JSON persistence through `ReadData` or existing corpus saves.

### 16. Migration from v2

Create `Migrating-from-v2.md` or add to Getting Started:

- no destructive automatic migration;
- old corpus files load with an empty EPL state;
- existing metadata, relationships, DataFrame, and `CrispGraph` remain;
- migration adapters are opt-in;
- documents and document metadata;
- topic and cluster assignments;
- selected metadata outputs;
- DataFrame rows/columns;
- legacy relationships;
- preview before apply;
- evidence bundle creation only;
- no automated cluster/topic-to-inference conversion;
- save, reload, and re-export test requirements.

## Per-Page Rewrite and Disposition Matrix

| Existing page                                        | Required v3 disposition                                                                                                                                        |
| ---------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Home.md`                                            | Rewrite substantially; add EPL lifecycle, new navigation, v3 scope, migration, MCP boundary.                                                                   |
| `Getting-Started.md`                                 | Rewrite substantially; add install, EPL entry point, workspace, first corpus, first evidence/inference workflow.                                               |
| `Steps.md`                                           | Replace with a v3 evidence-to-theory workflow. Preserve old computational steps as evidence production.                                                        |
| `Data-Import-Commands.md`                            | Retain and correct; add EPL persistence and legacy-corpus compatibility, not “findings” after import.                                                          |
| `Data-Linking-Commands.md`                           | Retain; clearly label legacy relationships and EPL typed links separately.                                                                                     |
| `Data-Filtering-Commands.md`                         | Retain; add EPL-safe materialization and corpus filtering guidance.                                                                                            |
| `Corpus-Manipulation-Commands.md`                    | Retain; clarify that direct metadata mutations are legacy state and EPL mutations use registry/services.                                                       |
| `Data-Analysis-Commands.md`                          | Retain with “candidate evidence” framing and links to EvidenceBundle, confidence, and alternatives.                                                            |
| `Machine-Learning-Commands.md`                       | Retain; add that model outputs are evidence candidates, not conclusions or causality.                                                                          |
| `Semantic-Search-Commands.md`                        | Retain; add source retrieval, evidence selectors, negative-case search, and provenance.                                                                        |
| `Cross-Modal-analysis.md`                            | Rewrite around joint displays and mixed-method integration statuses; retain ML syntax examples.                                                                |
| `Visualization-Commands.md`                          | Update; separate `crispviz` analytical visualizations from `crisp-epl graph-export`.                                                                           |
| `Examples-and-Workflows.md`                          | Rewrite major workflows to include evidence, alternatives, joint display, validation, decision, and lineage.                                                   |
| `Examples.md`                                        | Keep as navigation; refresh links to v3 workflows and EPL examples.                                                                                            |
| `Utilities-and-Troubleshooting.md`                   | Update; add EPL validation, duplicate IDs, unresolved references, stale YAML, and actor errors.                                                                |
| `Collaborative-Sense-making-with-AI-(MCP-Server).md` | Rewrite as v3 MCP/EPL page; add tool names and approval boundary.                                                                                              |
| `Human-Sense-making-and-triangulation.md`            | Rewrite around human agency, joint displays, alternatives, divergence, decisions, and audit.                                                                   |
| `Qualitative-Research-Philosophy.md`                 | Update; integrate interpretivist/constructivist philosophy with provenance and human agency.                                                                   |
| `Method-Selection-Guide.md`                          | Update; include integration purpose and EPL artifact output for each method.                                                                                   |
| `Glossary.md`                                        | Expand with EPL entities, confidence, lineage, joint display, legacy relationship, actor, provenance, and audit terms.                                         |
| `NLP-based-techniques.md`                            | Retain as candidate computational evidence page; add validation and provenance requirements.                                                                   |
| `Summarization-techniques.md`                        | Retain; remove implicit automatic finding language and require source/excerpt verification.                                                                    |
| `Latent-Dirichlet-Allocation.md`                     | Retain; describe topics as candidate patterns and not themes or theories.                                                                                      |
| `Predictive-Methods.md`                              | Retain; add evidence and alternative challenges, confidence limitations, and no causality claim.                                                               |
| `Regression.md`                                      | Retain; show coefficients as numeric evidence and require integration/lineage.                                                                                 |
| `DecisionTrees.md`                                   | Retain; show feature importance/rules as evidence candidates and require source comparison.                                                                    |
| `Topological-Data-Analysis.md`                       | Retain; describe structural regions as evidence and map documents through selectors.                                                                           |
| `Clustering.md`                                      | Retain; require cluster label provenance and qualitative case review.                                                                                          |
| `Semantic-filtering.md`                              | Retain; add negative-case and counterexample retrieval, and source selectors for joint displays.                                                               |
| `Visualization.md`                                   | Retain conceptually; separate analytical visualizations and EPL lineage exports.                                                                               |
| `Future-Plan.md`                                     | Rewrite; remove implemented 3.1 items and show 3.2+ roadmap.                                                                                                   |
| `What’s-Brewing:-Agent-Harness.md`                   | Rewrite or retire as speculative content; EPL agent workflows are now the implemented direction, but approval remains human and interactive UI remains future. |
| `COVID19-Tweets.md`                                  | Rewrite into a v3 mixed-data example with evidence bundles, alternatives, integration status, joint display, and decision request.                             |
| `Covid-narratives.md`                                | Rewrite with evidence migration, evidence bundles, inference, contradiction, lineage, and human review.                                                        |
| `Smishing-dataset.md`                                | Rewrite as a text-first to mixed-data EPL example with source-linked bundles and a challenge.                                                                  |
| `For-Review.md`                                      | Remove or convert to `Internal-Compatibility-Notes.md`; it is not user-facing v3 documentation.                                                                |

## Command and Flag Corrections

The wiki editor must verify all commands against the current implementation and avoid stale examples.

### CLI entry points

- `crisp`: corpus import and analytical operations;
- `crispt`: corpus manipulation, filtering, temporal/embedding/link operations;
- `crispviz`: analytical charts and graphs;
- `crisp-epl`: epistemic provenance commands.

### EPL group syntax

Use:

```bash
crisp-epl --inp ./corpus --format json list
crisp-epl --inp ./corpus --format json validate
crisp-epl --inp ./corpus --format json query why INF-001
crisp-epl --inp ./corpus export-yaml --out ./epl-project
```

Do not place `--format json` after `list` or imply that `--format yaml` is currently supported. Machine-readable supported formats are JSON/text, depending on the implementation. YAML is handled by projection commands.

### Human approval

Show no MCP approval command. Use:

```bash
crisp-epl --inp ./corpus approve INF-001 \
  --actor researcher-001 \
  --action activate \
  --rationale "Evidence and alternatives reviewed" \
  --save ./corpus
```

and the corresponding reject command.

### Migration

Use preview/apply semantics:

```bash
crisp-epl --inp ./corpus import-legacy
crisp-epl --inp ./corpus import-legacy --apply --save ./corpus
```

State that migration is copy-producing and does not rewrite legacy relationships or metadata. Default scope migrates nothing. Explain explicit source flags and DataFrame scopes:

```bash
crisp-epl --inp ./corpus import-legacy --include-documents
crisp-epl --inp ./corpus import-legacy --include-metadata
crisp-epl --inp ./corpus import-legacy --include-relationships
crisp-epl --inp ./corpus import-legacy --dataframe columns --dataframe-column tip_pct
crisp-epl --inp ./corpus import-legacy --dataframe rows --dataframe-row 0
```

Preview first. Require explicit human confirmation of scope before `--apply`.

### Graph export

Use:

```bash
crisp-epl --inp ./corpus graph-export --format json --out ./epl.json
crisp-epl --inp ./corpus graph-export --format graphml --out ./epl.graphml
crisp-epl --inp ./corpus graph-export --format gexf --out ./epl.gexf
```

Render an exported graph directly:

```bash
crispviz --inp ./epl.json --out ./visualizations --graph --graph-layout kamada_kawai
crispviz --inp ./epl.graphml --out ./visualizations --graph --graph-layout kamada_kawai
crispviz --inp ./epl.gexf --out ./visualizations --graph --graph-layout kamada_kawai
```

For direct graph-file input, `--inp` is the exported graph file, not a corpus directory. Graph rendering includes node summaries and EPL relation labels. Ask the human to confirm labels, excluded nodes or edges, relation interpretation, and publication/sharing.

### YAML projection

Use:

```bash
crisp-epl --inp ./corpus export-yaml --out ./epl-project
crisp-epl --inp ./corpus import-yaml --projection ./epl-project --save ./corpus
crisp-epl --inp ./corpus import-yaml --projection ./epl-project --allow-replace --save ./corpus
```

State that replacement is explicit and conflicts are reported.

## Example Transformation Pattern

Every old mixed-method example should be converted to the following visible pattern:

1. Input and corpus.
2. Qualitative evidence bundle.
3. Numeric evidence bundle.
4. Linkage unit and aggregation.
5. Computational outputs.
6. Alternative explanations.
7. Contradictory evidence.
8. Joint-display question and result.
9. Integration status.
10. Inference or proposition.
11. Confidence assessment and warnings.
12. Human decision request and rationale.
13. Lineage trace.
14. Saved corpus/YAML/graph output.

The example must not end at “topics align with coefficients” or “the cluster and theme converge.” It must identify what interpretation is supported, what scope applies, what challenges remain, and who approved activation.

## Content Quality Rules for the Wiki Editor

- Prefer `Corpus.epl` and EPL IDs in explanations of sense-making.
- Keep the v2 command reference accurate as a subordinate implementation section.
- Use source excerpts and stable references in examples.
- Mark model output as candidate evidence.
- Do not call a relationship or linkage a validated inference.
- Do not convert missing evidence into low confidence.
- Do not claim confidence is calibrated externally.
- Do not show AI as a human approver.
- Do not silently replace legacy relationships or graphs.
- Do not describe a side-by-side table as a joint display unless the comparison question and selectors are materialized.
- Do not promise interactive graph, timeline, dashboard, cloud, or multi-user features.
- Use UTC/ISO timestamps in examples and explain that actor IDs are claims without authentication.

## Required Cross-Links

The rewritten wiki should create these navigation relationships:

- Home -> Getting Started -> Version 3 Workflow.
- Home -> Epistemic Provenance -> Artifact Model -> Evidence/Migration.
- Home -> Joint Displays -> Mixed-Data Integration -> Confidence -> Human Decisions.
- EPL CLI and MCP pages -> Python API -> JSON/YAML -> Lineage.
- Data Import/Linking/Filtering/Analysis/ML -> Evidence Bundles and Joint Displays.
- Human Sense-making/Qualitative Philosophy/Method Selection -> Integration statuses and Theory Paths.
- Visualization -> Analytical graphs and EPL lineage graphs.
- Examples -> complete evidence-to-theory examples.
- Future Plan -> only features not implemented in version 3.1.

## Page Deletion and Redirect Strategy

An agent editing the GitHub wiki should:

1. Edit `Home.md` first.
2. Rewrite or add navigation pages before technique pages.
3. Retain existing page titles for backward-compatible URLs.
4. Replace obsolete content on same-named pages instead of creating duplicates.
5. Add an explicit “This is now an EPL evidence-aid page” callout at the top of implementation technique pages.
6. Delete `For-Review.md` only if the wiki owner authorizes removal; otherwise replace it with a visible `Internal Compatibility` page or remove it from navigation.
7. Decide whether `What’s-Brewing:-Agent-Harness.md` becomes a future roadmap page or a retired experimental note. Do not present DeepAgent-style extension as part of version 3.1 unless implementation exists.

## Validation Checklist

Before completion, the editing agent must verify:

### Content

- Every page mentioning findings explains whether the finding is computational output, evidence, proposition, inference, or human-approved theory.
- Every consequential EPL workflow shows a human confirmation or decision checkpoint.
- Every cross-modal example declares linkage unit and aggregation.
- Every mixed-method example labels integration status.
- Every MCP page states that MCP has no approval/rejection tools.
- Every MCP EPL page explains `migrate_legacy` preview, human apply confirmation, and `request_decision` pending-review behavior.
- Every MCP page distinguishes preview/proposal from apply/activation and describes human confirmation checkpoints.
- Every confidence example states that it is diagnostic and not calibrated.
- Every graph page distinguishes `CrispGraph` and `EplGraph`.
- Every EPL graph export page documents direct JSON/GraphML/GEXF input to `crispviz` and graph publication review.
- Every migration page states it is opt-in and copy-producing.
- Every migration page states that default scope migrates no source class and documents, metadata, relationships, and DataFrame objects require explicit opt-in.
- Every YAML page states that JSON is authoritative.

### Commands

- `crisp-epl --help` matches documented command names.
- `uv run crisp-epl --help` and installed `crisp-epl --help` both expose commands.
- Every documented legacy flag exists in the current repository or is clearly marked legacy/deprecated.
- Every EPL CLI example has `--inp` before the subcommand.
- Every write example has `--save` where appropriate.
- Human approval examples include `--actor` or identify `CRISP_T_ACTOR`.
- YAML projection examples use the actual projection directory structure.

### MCP

- `get_all_tools()` discovers all EPL tools.
- No documented MCP tool has `approve` or `reject` names.
- `request_decision` is described as pending human review, not approval.
- MCP actor fields are explicit.

### Links

- Every existing wiki link resolves to an existing new or retained page.
- No old v2-only link leads to a deleted page.
- The Home navigation includes EPL, CLI, MCP, YAML/JSON, lineage, confidence, and migration pages.
- Technique pages link back to the canonical EPL integration and methodology pages.

### Repository and Build

- Run a final Markdown link scan against the wiki clone.
- Run `uv run pytest` to detect repository or example drift.
- Run skill validation if wiki changes reference skill workflows.
- The primary `.agents/skills/crisp-cli/epistemic-sensemaking.md` reference must cover human confirmation checkpoints for both CLI and MCP workflows.
- Confirm primary skill paths use `.agents/skills/`; mirrored platform paths are linked or shared content and must not require independent copying or manual synchronization.
- Re-run `crisp-epl --help` after entry-point changes.
- Check sample `corpus.json` and YAML layouts against actual Pydantic models.
- Ensure no generated `site/` or repository files are added to the wiki as wiki pages.

## Execution Sequence for the Editing Agent

1. Clone the wiki repository into a temporary workspace.
2. Rewrite `Home.md` and the Getting Started/Steps/navigation files.
3. Add the EPL canonical pages before updating command pages.
4. Rewrite command pages in the existing filenames to preserve URLs.
5. Rewrite cross-modal, philosophy, MCP, human sense-making, and examples pages.
6. Mark NLP, ML, clustering, TDA, topic, and summarization pages as evidence-producing aids.
7. Rewrite Future Plan and remove implementation claims for already implemented 3.1 items.
8. Retire or redirect For-Review and agent-harness speculative content.
9. Update all inter-page links and the Home navigation.
10. Replace outdated v2 snippets with executable v3 examples.
11. Run command-help checks and link validation.
12. Run repository tests and skill validation if relevant.
13. Validate `.agents/skills/crisp-cli/SKILL.md`, `.agents/skills/crisp-cli/epistemic-sensemaking.md`, and `.agents/skills/crisp-mcp/SKILL.md`.
14. Confirm MCP and CLI skills contain the same proposal-versus-human-decision, migration, joint-display, theory-path, and graph-review rules.
15. Review the page set in Git diff form before committing or publishing.

## Definition of Done

The updated wiki is complete when:

- a first-time user can move from import to a traceable inference and human decision with explicit confirmation checkpoints;
- a v2 user can migrate without losing legacy analysis;
- every old page is retained, replaced, redirected, or retired explicitly;
- computational outputs are clearly distinguished from evidence and theory;
- mixed-data integration is described through joint displays and integration statuses;
- all EPL CLI and MCP surfaces match the implementation;
- Graph, JSON, YAML, confidence, monitoring, migration, joint-display, direct graph-file visualization, and human confirmation boundaries are clear;
- CRISP-T CLI and MCP skills include the same proposal-versus-human-decision, migration, joint-display, theory-path, graph-review, and graph-publication confirmation rules;
- no future feature is presented as implemented;
- every wiki page links back to the canonical v3 workflow and terminology.
