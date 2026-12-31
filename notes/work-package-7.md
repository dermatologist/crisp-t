# Work Package 7: Documentation and Compatibility

## Status

Implemented in the version 3.1 repository increment.

This work package consolidates EPL documentation, CLI and MCP guidance, migration instructions, and compatibility coverage across the repository.

## Delivered

- Added `docs/EPL.md` as the main EPL data-model and workflow guide.
- Added the EPL page to `mkdocs.yml` navigation.
- Updated `README.md` with the `crisp-epl` CLI workflow.
- Updated `docs/MCP_SERVER.md` with EPL MCP tools and the human approval boundary.
- Updated `notes/INSTRUCTION.md` with a version 3.1 evidence-to-theory sequence.
- Updated `docs/DEMO.md` with an optional EPL workflow.
- Added `tests/test_epl_wp7.py` for backward compatibility and documentation discoverability.

## Documentation Coverage

The EPL guide documents:

- JSON as the normal runtime authority.
- YAML as an opt-in editable projection.
- Non-destructive legacy migration behavior.
- Evidence, proposition/inference, alternative, decision, and theory-path workflow.
- CLI proposal and human approval commands.
- MCP proposal tools and missing MCP approval tools.
- Confidence as diagnostic evidence support, not a calibrated probability.
- Graph exports and structured lineage queries.
- Unknown fields, duplicate IDs, and replacement conflict rules.
- Deferred interactive graph and collaboration capabilities.

## Compatibility Coverage

The WP7 tests verify:

- A pre-3.1 corpus JSON loads with an empty EPL state.
- Existing legacy relationships remain unchanged.
- Saving and reloading a 3.1 corpus preserves EPL artifacts.
- Numeric DataFrame and legacy metadata/graph fields remain present.
- Migration preview/apply does not rewrite legacy metadata.
- README, MCP, instruction, and demo material expose the EPL workflow.

## Backward Compatibility Assumptions

- Existing corpora without `epl` deserialize through `EpistemicState` default factory behavior.
- Existing `metadata["relationships"]` records remain unchanged by EPL migration.
- Existing `metadata["graph"]` remains the analytical graph authority.
- Existing `CrispGraph` code is not reinterpreted or replaced.
- `corpus.json` remains the canonical persisted representation.
- `corpus_df.csv` remains the separate DataFrame persistence path.
- YAML never loads silently during ordinary corpus initialization.

## Migration and User Guidance

Migration guidance states that migration creates evidence bundles but does not interpret existing topic, cluster, sentiment, or numeric outputs as propositions or inferences.

The documentation distinguishes:

- Traceability actor strings, which are not authentication.
- MCP proposal behavior, which cannot approve protected transitions.
- Interactive CLI approval/rejection, which records human decisions.
- YAML replacement, which requires explicit conflict handling.

## Verification

Focused WP7 suite:

```text
uv run pytest tests/test_epl_wp7.py -o addopts='' -q
```

Result: `4 passed`.

Complete EPL suite:

```text
uv run pytest tests/test_epl.py tests/test_epl_wp2.py tests/test_epl_wp3.py tests/test_epl_wp4.py tests/test_epl_wp5.py tests/test_epl_wp6.py tests/test_epl_wp7.py tests/model/test_corpus.py tests/test_read_corpus_json.py -o addopts='' -q
```

Result: `62 passed`.

Lint:

```text
uv run ruff check tests/test_epl_wp7.py src/crisp_t/epl
```

Result: all checks passed.

Documentation:

```text
uv run mkdocs build
```

Result: documentation built successfully.

Strict MkDocs was not used as a final gate because the repository has existing cross-page relative-link and missing-annotation warnings unrelated to WP7. The EPL page itself is generated and linked in navigation.

## Exit-Criteria Assessment

- README, instruction, demo, and MCP documentation: updated.
- EPL data-model and workflow page: added and linked.
- JSON/YAML authority and migration guidance: documented.
- Actor limitations and confidence semantics: documented.
- Backward compatibility and migration behavior: tested.
- Existing relationships and graph behavior preserved: tested and explicitly separated.
- End-to-end evidence-to-theory workflow is documented for Python/CLI/MCP use.

## Final Assumptions Check

- The `docs/` source is the authoritative MkDocs input, while `site/` is generated output.
- Documentation links in repository Markdown are separate from MkDocs relative-link resolution.
- Existing repository-wide MkDocs warnings do not invalidate generation of the new EPL page.
- No legacy corpus, relationship, graph, or DataFrame behavior was modified for WP7.
- Compatibility tests use real Pydantic and `ReadData` paths rather than isolated serialization mocks.
