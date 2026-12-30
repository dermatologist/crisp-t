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

## Joint display requirements

A joint display should declare:

- research question;
- evidence streams;
- source selectors;
- comparison dimensions;
- expected output fields;
- responsible party;
- provenance;
- unresolved or missing evidence.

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
- An AI or tool actor may propose, challenge, summarize, or assess confidence.
- Protected activation, validation, deprecation, confidence override, and artifact replacement require a human `Decision` with rationale.
- An approval must target the current artifact version.

## Reporting

Every report should separate:

- participant or source accounts;
- computational outputs;
- structured evidence;
- qualitative interpretations;
- numeric findings;
- integration statements and status;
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
