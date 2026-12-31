---
name: crisp-cli
description: epistemic and mixed-data sense-making using crisp-t CLI tools. use for qualitative or mixed-methods analysis, evidence and alternative tracking, joint displays, lineage, confidence assessment, human decisions, theory paths, grounded theory, thematic analysis, reflexive thematic analysis, qualitative content analysis, and framework analysis.
---

# CRISP-T Epistemic Mixed-Data Sense-Making

## Purpose

Use CRISP-T to build inspectable epistemic reasoning across assumptions, methods, evidence, interpretations, alternatives, human decisions, and theory. Treat computation as an aid to interpretation, not a substitute for qualitative reasoning.

Read [EPL sense-making reference](epistemic-sensemaking.md) before substantive analysis. It defines the primary sense-making loop, integration statuses, joint displays, confidence rules, and lineage checks.

## Start by selecting the methodology

Before substantive analysis, ask the user which methodology to adopt:

1. Constructivist grounded theory (Charmaz default for grounded theory)
2. Thematic analysis
3. Reflexive thematic analysis
4. Qualitative content analysis
5. Framework analysis
6. Mixed-methods analysis
7. Unsure: recommend a method from the research question and intended output

Also confirm the following:

1. Research question.
2. Expected output.
3. Data types.
4. Unit of analysis.
5. Whether data collection is complete.
6. Role of numeric data.
7. If external web or scholarly research is relevant to the analysis, explain why and obtain the user's permission before using it.

Use this decision guide when recommending a method:

- **Constructivist grounded theory**: develop an explanatory account of a process through iterative coding, comparison, memoing, sampling, and category integration.
- **Thematic analysis**: identify and interpret patterned meaning across a dataset.
- **Reflexive thematic analysis**: construct themes through recursive interpretation while treating researcher subjectivity as an analytic resource.
- **Qualitative content analysis**: systematically describe or interpret content using inductive, deductive, or combined categories; counts may support but not replace interpretation.
- **Framework analysis**: compare cases and predefined/emergent dimensions in a matrix, especially for applied, policy, clinical, implementation, or evaluation questions.
- **Mixed methods**: integrate qualitative and numeric evidence for convergence, explanation, expansion, development, sampling, or contradiction analysis.

Declare the selected methodology and intended analytic product in the report. If a complete methodology cannot be followed, describe the work accurately as an exploratory analysis or as using selected techniques.

## Epistemic sense-making rules

- Start with an integration question and method, not an analysis command.
- Separate assumptions, source accounts, computational outputs, numeric findings, and integrated inferences.
- Convert selected evidence into `EvidenceBundle` objects with stable source references and provenance.
- Record the integration status: convergence, complementarity, expansion, explanation, development, sampling, contradiction, or unresolved.
- Create a `Proposition` or `Inference` only after the evidence stream and scope are bounded.
- Challenge every inference with a credible alternative and contradiction evidence.
- Use a `JointDisplay` to compare qualitative and numeric streams; do not report side-by-side summaries as if they were integrated.
- Preserve confidence history and unknown evidence quality. Confidence is diagnostic evidence support, not probability or truth.
- Use `crisp-epl validate`, structured lineage queries, and graph exports to answer why evidence supports an inference.
- Do not activate or validate a protected inference by command or convenience. Ask for human review and record a `Decision`.
- Pause before migration apply, YAML replacement, joint-display interpretation, theory-path completion, and graph publication or sharing.
- A high-confidence claim must retain an alternative or approved rationale for why no credible alternative is present.

- Read a purposeful, varied sample before broad automation.
- Define the unit of storage, coding, comparison, case, linkage, and inference.
- Keep every accepted code, category, or theme traceable to source excerpts and context.
- Compare cases, groups, sources, time periods, supporting evidence, and negative or deviant cases.
- Write analytic memos throughout; a report is not a substitute for memoing.
- Separate participant accounts, researcher interpretations, computational outputs, numeric findings, and integrated inferences.
- Do not select findings solely by frequency, topic weight, model probability, centrality, sentiment magnitude, or statistical significance.
- Record alternative interpretations, missing perspectives, contradictions, and limitations.

For constructivist grounded theory, use Charmaz's tradition unless the user requests another. Apply initial and focused coding, constant comparison, memo writing, theoretical sampling or documented corpus-based theoretical retrieval, category development, negative-case analysis, theoretical integration, and theoretical sufficiency. Do not present open/axial/selective coding as mandatory for Charmaz.

## Computational guardrails

Automated topics, clusters, keywords, entities, sentiment labels, embeddings, similarities, classifications, and regressions are computational outputs. Use them as candidate patterns, retrieval aids, comparison prompts, sampling aids, negative-case searches, triangulation evidence, or challenges to interpretation.

Do not automatically label computational outputs as qualitative codes, themes, categories, core categories, or theory. A machine suggestion becomes an accepted qualitative code only after reviewing the source in context, considering alternatives, comparing incidents where possible, and documenting the human decision. Preserve output origin and rejected suggestions.

Topic assignment is required when downstream CRISP-T document-level topic analysis depends on it; it is not a methodological requirement for all qualitative research.

## Core commands

Four main CLI entry points are available:

- **`crisp`**: Main analysis engine for text/NLP, ML, and visualization workflows.
- **`crispt`**: Corpus management, document manipulation, semantic search, and relationships.
- **`crispviz`**: Charts, word clouds, graphs, and LDA visualizations.
- **`crisp-epl`**: Evidence, inference, decision, confidence, lineage, YAML, and graph workflows.

If a command is not found, prefix it with `uv run`. If that fails, use the project environment with `uv run` or `.venv/bin/crisp`. If CRISP-T is not available locally or in the active environment, install the released package from PyPI according to the repository README:

```bash
pip install "crisp-t[ml]"
```

`[ml]` is the default installation for CRISP-T analysis workflows. Add XGBoost only when required:

```bash
pip install "crisp-t[ml,xg]"
```

Development only: from a CRISP-T repository checkout, include test and documentation tooling separately:

```bash
uv sync --group dev
```

Before analysis, inspect the active command options:

```bash
uv run crisp --help
uv run crispt --help
uv run crispviz --help
uv run crisp-epl --help
```

Pay attention to all CLI tips and warnings.

## Required artifact locations

- Use `<repository-root>/workspace/` for every corpus, result JSON, report, and visualization.
- Create it once with `mkdir -p workspace`.
- Keep the unmodified imported corpus in `workspace/corpus/` and reuse it with `--inp`.
- Use `workspace/reports/` only for human-readable reports.
- Use `workspace/visualizations/` only for generated images or HTML.
- Keep qualitative artifacts under `workspace/qualitative/`, including codes, excerpts, memos, comparisons, categories, sampling decisions, and audit records.
- Preserve the EPL state in `workspace/corpus/corpus.json`; use `crisp-epl export-yaml --out workspace/epl/` only for an editable projection and import it explicitly.
- Intermediate corpora may use descriptive directories under `workspace/`, such as `workspace/corpus_topics/` or `workspace/corpus_assigned/`.
- Do not create top-level `analysis_output`, `results`, or `visualizations` directories unless the user asks.
- If source CSVs are in `./downloads`, import from there but write generated artifacts to `workspace/`.
- Inspect existing filenames before overwriting.

## Staged epistemic workflow

### 1. Establish the integration question and method

- Select and declare the methodology and the intended theoretical or practical product.
- Confirm the research question, cases, analytic units, data types, missingness, and purpose of mixing.
- Name the integration status sought: convergence, complementarity, expansion, explanation, development, sampling, contradiction, or unresolved.
- Record assumptions and method choices before using computational tools.

### 2. Import and verify the corpus

```bash
uv run crisp --source downloads --unstructured review --out workspace/corpus
uv run crispt --inp workspace/corpus --print
uv run crispt --inp workspace/corpus --df-cols --print
```

Confirm source lineage, document/row identity, timestamps, text fields, numeric fields, missingness, and the exact text-to-row linkage unit.

### 3. Build bounded evidence bundles

- Read a purposeful varied sample.
- Create source-linked qualitative memos and, where useful, migrate only explicitly selected results with `crisp-epl import-legacy` preview.
- Use `create_evidence_bundle`-equivalent evidence records or `crisp-epl` Python APIs for qualitative excerpts, numeric variables/rows, metadata, and method results.
- Record inclusion/exclusion rationale, extraction method, quality, directness, and source references.
- Never copy a topic, cluster, coefficient, or sentiment score into an evidence bundle without provenance and source context.

### 4. Run method-appropriate analysis selectively

- Use text and numeric commands for a stated evidentiary purpose, not to generate broad lists of “findings.”
- Validate computational outputs against source excerpts and negative/deviant cases.
- Use `crispt --add-rel` or typed EPL links for validated connections; inspect the existing relationship separately from EPL lineage.
- Explicitly link the text and numeric units and aggregation logic before interpretation.

### 5. Create and challenge propositions or inferences

- Propose a bounded proposition or inference only after evidence bundles exist.
- Add assumptions and methods that produced the evidence.
- Add an alternative explanation and contradiction links.
- If evidence is insufficient or unresolved, preserve that status instead of raising confidence.
- Use `crisp-epl validate` and `LineageQuery` before drafting a synthesis.

### 6. Materialize a joint display

- Declare the research question, unit of analysis, linkage, evidence streams, selectors, comparison dimensions, output fields, responsible party, and provenance.
- Give each stream a stable ID and human-readable label, plus unit, datatype, join key, aggregation, and description when relevant.
- Use only document IDs, document metadata fields, corpus metadata paths, DataFrame rows/columns, EPL artifacts, or saved query results.
- Preserve per-stream resolved, partial, unresolved, stale, or unsupported status.
- Use bounded summaries and keyed previews instead of raw flattened arrays.
- Label the proposed result as convergence, complementarity, expansion, explanation, development, sampling, contradiction, or unresolved.
- Present the human summary and unresolved items, then ask for correction or confirmation before treating the integration status as human-reviewed.

### 7. Assess confidence and request human review

- Run the heuristic as a diagnostic and inspect its components.
- Preserve unknown quality rather than converting it to low quality.
- Request a human decision for activation or validation; MCP and AI actors cannot approve protected transitions.
- Record rationale, target version, previous status, and the evidence snapshot in the decision and audit trail.
- Present accept, reject, and modify choices explicitly. Do not convert a heuristic confidence score into approval.

### 8. Trace theory and report

- Trace why, evidence, assumptions, contradictions, alternatives, impact, and history.
- Export GraphML/GEXF/JSON where a graph view is useful.
- Render an exported graph directly when requested:

```bash
uv run crisp-epl --inp workspace/corpus graph-export --format graphml --out workspace/visualizations/PATH-001.graphml
uv run crispviz --inp workspace/visualizations/PATH-001.graphml --out workspace/visualizations --graph --graph-layout kamada_kawai
```

For direct graph-file input, `--inp` is the JSON, GraphML, or GEXF file, not a corpus directory.

- Review graph nodes, typed relations, excluded items, and interpretation with the human before publication or sharing.
- Build a theory path only after the inference, alternatives, evidence, confidence, and human decision are traceable.
- Before completion, confirm every theory-path artifact ID and edge ID, scope, and unresolved limitation.
- Generate visualizations and reports under the existing workspace conventions.
- Separate source accounts, computational outputs, evidence, integrated interpretations, alternatives, decisions, confidence, and limitations in the final report.

## High-signal operating rules

- Work step by step; do not run unrelated analyses together.
- Save meaningful intermediate results with `--out` under `workspace/`.
- Preserve `workspace/corpus/` unchanged.
- Use `--num` for document/topic limits and `--rec` for row/result limits while testing.
- Use `--filters` only after verifying that the field exists.
- Use `crispt --relationships` and `crispt --print` to inspect metadata and explicit links.
- Clear cache with `--clear` if results appear stale or features changed.
- If a step is slow, reduce data with filters, `--num`, or `--rec`.
- If a step fails, report the exact error, try a simpler neighboring analysis, and continue when methodologically defensible.
- Generate the report as analysis proceeds, but keep analytic memos separate from the final narrative.

## Key concepts and flags

### Corpus structure

- **Documents**: Interviews, focus groups, field notes, observations, documents, open-ended responses, or other text entries.
- **DataFrame**: Numeric or structured attributes such as age, income, ratings, survey responses, or outcomes.
- **Relationships**: Explicit links among documents, text findings, and numeric rows or variables.
- **Metadata**: Tags, timestamps, source information, case identifiers, and analytic provenance.

### Linkage methods

- **`id`**: Direct document-to-row matching by identifier.
- **`embedding`**: Semantic-similarity linkage.
- **`temporal`**: Time-based linkage using nearest, window, or sequence logic.
- **`keyword`**: Linkage through extracted keywords or topics.

### Aggregation strategies

- **`majority`**: Most common class for classification.
- **`mean`**: Average value for regression.
- **`first`**: First encountered value.
- **`mode`**: Most frequent value.

### Important flags

- **`--clear`**: Use before `--assign` if filters or data changed.
- **`--linkage`**: Required when the outcome is a text field.
- **`--unstructured`**: Mark every free-text CSV column for proper analysis.

### File formats

- **Corpus**: `corpus.json` and `corpus_df.csv` in the selected `--out` directory.
- **Visualizations**: PNG or HTML in the selected visualization directory.
- **Metadata**: Embedded in `corpus.json`; inspect with `--print`.

## Error handling

| Error                         | Likely cause                    | Response                                                        |
| ----------------------------- | ------------------------------- | --------------------------------------------------------------- |
| `Cache error before --assign` | Cache from a previous run       | Use `--clear`                                                   |
| `Outcome not found`           | Incorrect column or field name  | Verify with `crispt --df-cols` or `crispt --print`              |
| `ML features mismatch`        | Features changed after training | Clear cache and retrain                                         |
| `Linkage failed`              | Insufficient data or metadata   | Verify IDs/timestamps or use a simpler linkage method           |
| `Visualization empty`         | Required analysis was not run   | Run the relevant `--topics`, `--tdabm`, or `--graph` step first |

## Performance notes

- **Large corpora (1000+ documents)**: Test with `--num` and filters, then expand deliberately.
- **Topic modeling**: Use a smaller `--num` while testing; 3-5 topics is a practical initial diagnostic, not a methodological default.
- **TDABM/graphs**: Save intermediate results because these are more expensive.
- **Semantic search**: Initialization may make the first run slower.
- **ML training**: Sample or filter large datasets before full training.

## Example workflow

```bash
# Create directories and import one CSV.
mkdir -p workspace/reports workspace/visualizations workspace/qualitative
uv run crisp --source downloads --unstructured review --out workspace/corpus

# Verify corpus and numeric columns.
uv run crispt --inp workspace/corpus --print
uv run crispt --inp workspace/corpus --df-cols --print

# After reading and initial qualitative interpretation, run topic analysis.
uv run crisp --inp workspace/corpus --topics --num 5 --out workspace/corpus_topics
uv run crisp --inp workspace/corpus_topics --clear --assign --out workspace/corpus_assigned

# Use sentiment and numeric analysis as labeled computational evidence.
uv run crisp --inp workspace/corpus_assigned --sentiment --out workspace/corpus_text_results
uv run crisp --inp workspace/corpus_assigned --regression --outcome rating --include 100g_USD --out workspace/regression_results

# Generate visualizations.
uv run crispviz --inp workspace/corpus_assigned --out workspace/visualizations --wordcloud --ldavis

# Filter only after verifying the field.
uv run crisp --inp workspace/corpus_assigned --clear --filters "region=North" --assign --out workspace/north_region
```

For a CSV with a free-text column named `review`, the shortest CRISP-T computational workflow is:

```bash
mkdir -p workspace/reports workspace/visualizations workspace/qualitative
uv run crisp --source downloads --unstructured review --out workspace/corpus
uv run crispt --inp workspace/corpus --print
uv run crisp --inp workspace/corpus --topics --num 5 --out workspace/corpus_topics
uv run crisp --inp workspace/corpus_topics --clear --assign --sentiment --out workspace/corpus_assigned
uv run crispviz --inp workspace/corpus_assigned --out workspace/visualizations --wordcloud --ldavis
```

This is not, by itself, a complete qualitative methodology. Interpret and validate outputs according to the method selected with the user. Do not leave artifacts in `analysis_output/`, the source folder, or an ad hoc top-level directory.
