# EPL Sense-Making Reference

Use this reference when an agent builds or updates an epistemic reasoning record in CRISP-T.

## Core unit

An accepted interpretation is not a report paragraph. It is an artifact with:

- assumptions and methods;
- source-linked evidence;
- supporting and contradictory links;
- alternative explanations;
- confidence history;
- a responsible human or AI actor;
- a human decision before protected activation or validation.

Do not promote a topic, cluster, sentiment score, regression coefficient, or theme merely because computation produced it. These outputs are proposals or evidence candidates until reviewed in context.

## Sense-making loop

1. **State the integration question.** Name the construct, population/case, data streams, and the relation sought: convergence, complementarity, expansion, explanation, development, sampling, or contradiction.
2. **Create a bounded evidence bundle.** Select source references and record inclusion/exclusion rationale. Keep qualitative excerpts, numeric rows/columns, metadata, and method provenance separate.
3. **Compare with alternatives.** Identify at least one plausible rival explanation and negative or deviant evidence.
4. **Create a proposition or inference.** A proposition is a claim with scope and conditions. An inference is the interpretation linking evidence and alternatives.
5. **Challenge it.** Search for contradictory sources, missing contexts, method limits, and another explanation that fits the same evidence.
6. **Create a joint display.** Materialize the qualitative and numeric streams into a declared comparison without executing arbitrary expressions.
7. **Record confidence.** Use the heuristic as a diagnostic only. Preserve unknown quality and directness; do not silently convert missing evidence into low confidence or certainty.
8. **Request human review.** MCP and proposal APIs may propose and challenge. The human uses `crisp-epl approve` or `crisp-epl reject`; AI actors cannot approve protected transitions.
9. **Trace lineage.** Answer why, evidence, assumptions, contradictions, alternatives, impact, and history from the graph rather than from a prose memory.
10. **Promote to theory cautiously.** Build a theory path only after evidence, alternatives, decisions, and audit history support the claimed scope.

## Mixed-method integration statuses

Record the relation explicitly:

- **Convergence:** separate streams support the same interpretation within comparable scope.
- **Complementarity:** streams illuminate different dimensions and jointly enrich the interpretation.
- **Expansion:** one stream reveals breadth, mechanism, context, or consequence beyond the other.
- **Explanation:** one stream explains a pattern observed in another.
- **Development:** one stream shapes sampling or follow-up work for the other.
- **Sampling:** the streams establish or refine case selection.
- **Contradiction:** streams disagree, qualify, or remain unresolved.
- **Unresolved:** evidence is insufficient; preserve uncertainty and specify what would resolve it.

Do not force convergence. A well-documented divergence is a finding and should create an alternative or challenge artifact.

## Human confirmation checkpoints

Pause and ask for human review at each consequential EPL boundary:

- **Migration:** preview scope and source counts. Ask before applying migration or changing DataFrame, document, metadata, or relationship scope.
- **Evidence:** confirm inclusion/exclusion rationale, source references, quality, directness, and whether a bundle is source material or an interpreted finding.
- **Joint display:** confirm stream labels, units, datatype, join key, aggregation, representative records, integration status, unresolved streams, and limitations.
- **Inference/proposition:** confirm scope, conditions, alternatives, contradiction evidence, and the human responsible for protected review.
- **Theory path:** confirm every artifact ID and edge ID, scope, alternatives, decisions, confidence, and limitations.
- **YAML replacement/import:** confirm conflicts and the replacement scope before importing a projection over current EPL state.
- **Graph publication:** graphs are review aids, not findings or approvals. Ask before sharing or presenting a graph as a validated conclusion.

At a protected boundary, present a concise review summary and stop until the human responds. AI and tool actors may propose, challenge, summarize, assess confidence, export, or visualize. Only a human `Decision` can activate or validate a protected artifact.

## Joint display requirements

A joint display should declare:

- research question;
- unit of analysis;
- typed evidence streams with stable stream IDs and labels;
- source selectors and source references;
- units, datatype, join key, and aggregation where applicable;
- comparison dimensions;
- expected output fields;
- responsible party and provenance;
- integration status: convergence, complementarity, expansion, explanation, development, sampling, contradiction, or unresolved;
- resolved, partial, unresolved, stale, or unsupported stream status;
- bounded human-readable records or summaries rather than unlabeled raw arrays;
- unresolved or missing evidence and limitations.

A joint-display summary should lead the human view. The machine snapshot may preserve keyed previews and source references for AI and round-trip use.

Do not infer a human conclusion from an integration status. The status is a proposed classification until the user confirms or replaces it.

Allowed materialization selectors are document IDs, document metadata fields, corpus metadata paths, DataFrame rows/columns, EPL artifacts, and saved query results. Arbitrary Python, pandas expressions, shell commands, or copied content without source references are not allowed.

## Evidence quality

Before confidence or activation:

- check source reliability and methodology rigor;
- distinguish unknown from low quality;
- verify sample size and directness when known;
- record bias notes;
- count independent source types and method types;
- identify contradictions and missing assessments.

## Lineage checks

Before accepting an inference, answer:

1. Why do we believe it?
2. What evidence supports it?
3. What assumptions and methods produced it?
4. What contradicts or qualifies it?
5. Which alternatives remain credible?
6. Who proposed and approved it?
7. What changed between confidence assessments?
8. Which evidence is missing, stale, or invalid?

Use `LineageQuery` or `crisp-epl query/history` for these checks. Do not reconstruct provenance only from prose.

## Human agency

- A claimed `human` actor may propose, review, approve, reject, or override.
- An AI or tool actor may propose, challenge, summarize, assess confidence, preview migration, materialize a joint display, export a graph, or render a graph.
- AI output is draft or proposed evidence. It does not carry human approval.
- Protected activation, validation, deprecation, confidence override, and artifact replacement require a human `Decision` with rationale.
- An approval or rejection must target the current artifact version.
- MCP `request_decision` creates pending human review. It does not approve or reject.
- Migration apply, YAML replacement, and protected transitions must not be performed silently after a request or proposal.

When asking for human review, report:

1. the exact artifact or operation;
2. the current version;
3. proposed or changed content;
4. evidence and alternatives considered;
5. unresolved streams or missing evidence;
6. the requested action and consequence;
7. a concise accept/reject/modify response format.

## Theory paths and graph review

A theory path is a reviewable artifact, not evidence and not automatic theory. Before proposing it as complete:

- verify that every `artifact_id` exists and belongs in scope;
- verify that every `edge_id` exists and has the intended relation;
- check for unsupported claims, missing alternatives, unresolved evidence, and stale confidence;
- show the human-readable scope, evidence, contradiction, and decision context;
- ask for human confirmation of the path and separate confirmation of protected inference activation.

A graph export is a lineage view. Export JSON, GraphML, or GEXF for machine and desktop review:

```bash
uv run crisp-epl --inp workspace/corpus graph-export --format graphml --out workspace/visualizations/PATH-001.graphml
```

Render an exported graph directly:

```bash
uv run crispviz --inp workspace/visualizations/PATH-001.graphml --out workspace/visualizations --graph --graph-layout kamada_kawai
```

For graph-file input, `--inp` is the JSON, GraphML, or GEXF file, not a corpus directory. Graph visualizations show structure and typed relations; they do not approve or validate a theory. Ask the human to confirm labels, excluded nodes or edges, relation interpretation, and whether a visual is ready to publish or share.

## Migration and legacy-data review

Migration is opt-in and copy-producing. Default migration scope does not migrate documents, metadata, relationships, or DataFrame objects.

Before apply:

1. run and show the preview;
2. identify new candidate artifacts and source counts;
3. confirm whether documents, metadata, relationships, columns, or selected rows are in scope;
4. state that migrated candidates require review and are not interpreted findings;
5. wait for explicit human confirmation before applying.

## Reporting

Every report should separate:

- participant or source accounts;
- computational outputs;
- structured evidence;
- qualitative interpretations;
- numeric findings;
- integration statements and status;
- joint-display stream labels and linkage;
- theory-path artifact and edge coverage;
- contradictions and alternatives;
- confidence history;
- human decisions;
- limitations and unresolved questions.

## Method-specific interpretation

EPL does not replace the methodology. It makes the methodology inspectable:

- grounded theory: build propositions and theoretical categories while recording constant comparison and theoretical sampling;
- reflexive thematic analysis: record researcher subjectivity and interpretive alternatives;
- qualitative content analysis: preserve category criteria and source counts without equating frequency with meaning;
- framework analysis: create explicit dimensions and compare cases in a joint display;
- mixed methods: integrate streams and label convergence, divergence, or expansion explicitly.
