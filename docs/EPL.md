# Epistemic Provenance Layer

CRISP-T 3.1 records how evidence, assumptions, interpretations, decisions, and theory paths relate. The EPL is additive: existing corpus documents, DataFrames, metadata, relationships, and `CrispGraph` output remain unchanged.

## Authority and Migration

- `corpus.json` remains the canonical saved corpus representation.
- `Corpus.epl` is a typed Pydantic state loaded automatically for legacy corpora.
- Legacy corpora without EPL data create an empty state.
- Migration is opt-in and copy-producing. It creates source-linked migration-candidate evidence bundles but does not interpret documents, metadata, relationships, topics, clusters, sentiment, or numeric results as findings.
- Documents, metadata keys, relationships, DataFrame columns, and DataFrame rows are migrated only when explicitly selected. The default scope migrates no legacy objects.
- DataFrame row migration requires explicit `dataframe_rows` indexes. Column migration optionally accepts `dataframe_columns`; without that list, all available columns are selected.
- Migrated candidates carry unknown quality assessments and `legacy-migration`/`migration-candidate` tags. Human or AI-proposed evidence bundles are required for interpretive claims.
- Preview reports source counts separately from artifact counts, including available DataFrame rows that remain unmigrated.
- YAML is an editable projection, never a silently loaded second authority.

CLI example:

```bash
crisp-epl --inp workspace/corpus import-legacy
crisp-epl --inp workspace/corpus import-legacy --apply --dataframe columns --dataframe-column tip_pct
crisp-epl --inp workspace/corpus import-legacy --apply --dataframe rows --dataframe-row 8
```

## Evidence to Theory Workflow

```text
Existing corpus analysis
  -> evidence bundle
  -> proposition or inference
  -> alternative explanation
  -> human decision
  -> active theory path
```

## Python API

```python
from src.crisp_t.epl import EplRegistry, EvidenceBundle, Inference, LineageQuery

registry = EplRegistry(corpus)
```

The public package exposes registries, validators, confidence and decision services, graph/query adapters, YAML serialization, and legacy migration.

## CLI Workflow

Use `crisp-epl --inp ./corpus --format json` for machine-readable output.

```bash
crisp-epl --inp ./corpus list --format json
crisp-epl --inp ./corpus propose-inference --actor researcher-001 --title "Care pattern" --summary "Pattern summary" --statement "Care predicts satisfaction" --save ./corpus
crisp-epl --inp ./corpus challenge-inference INF-001 --actor researcher-001 --statement "Context may explain the association" --save ./corpus
crisp-epl --inp ./corpus validate
crisp-epl --inp ./corpus approve INF-001 --actor researcher-001 --action activate --rationale "Evidence reviewed" --save ./corpus
crisp-epl --inp ./corpus export-yaml --out ./epl-project
crisp-epl --inp ./corpus import-yaml --projection ./epl-project --save ./corpus
```

Write operations require `--actor` or `CRISP_T_ACTOR` unless an operation is read-only. Protected approval and rejection belong to the interactive CLI. MCP actors are provenance claims and cannot approve.

## MCP Workflow

The MCP EPL tools include:

- `propose_assumption`
- `propose_inference`
- `challenge_inference`
- `create_evidence_bundle`
- `generate_joint_display`
- `trace_lineage`
- `build_theory_path`
- `detect_assumption_drift`
- `assess_confidence`
- `validate_epl`
- `request_decision`

MCP proposal tools mutate the loaded in-memory corpus but persist only when `save_corpus` is called. MCP does not expose `approve` or `reject` tools.

## Confidence

Confidence scores are transparent diagnostic evidence-support values, not posterior probabilities or externally calibrated accuracy estimates.

Unknown quality and directness remain unknown rather than being silently converted to low quality. A high score also requires adequate coverage and an alternative explanation or approved human decision.

## Lineage and Graph Export

```bash
crisp-epl --inp ./corpus query why INF-001
crisp-epl --inp ./corpus history INF-001
crisp-epl --inp ./corpus graph-export --format json --out ./epl.json
crisp-epl --inp ./corpus graph-export --format graphml --out ./epl.graphml
crisp-epl --inp ./corpus graph-export --format gexf --out ./epl.gexf
```

Exported graph files can be rendered directly with `crispviz`:

```bash
crispviz --inp ./epl.json --out ./visualizations --graph --graph-layout kamada_kawai
crispviz --inp ./epl.graphml --out ./visualizations --graph --graph-layout kamada_kawai
crispviz --inp ./epl.gexf --out ./visualizations --graph --graph-layout kamada_kawai
```

For graph-file input, `--inp` is the exported file, not a corpus directory. Graph export keeps EPL artifact summaries and typed relations; the resulting PNG includes edge relation labels.

Exported graph files can also be rendered directly by `crispviz`:

```bash
crispviz --inp ./epl.json --out ./visualizations --graph --graph-layout kamada_kawai
crispviz --inp ./epl.graphml --out ./visualizations --graph --graph-layout kamada_kawai
crispviz --inp ./epl.gexf --out ./visualizations --graph --graph-layout kamada_kawai
```

For graph-file input, `--inp` is the exported JSON/GraphML/GEXF file, not a corpus directory. The generated PNG includes node summaries and EPL relation labels.

Rejected and deprecated links remain in history but are excluded from default justification paths.

## JSON and YAML Rules

- JSON: normal saved corpus authority.
- YAML: editable opt-in projection.
- Replacement: requires explicit `allow_replace=True` or `--allow-replace` after conflict review.
- Unknown fields: rejected by default.
- Duplicate IDs: rejected in a batch.
- Comments: preserved best-effort by the round-trip YAML serializer.

## Limitations

The version 3.1 implementation does not provide interactive graph rendering, natural-language query parsing, authenticated roles, database persistence, notifications, or multi-user conflict merging. These remain future roadmap items.
