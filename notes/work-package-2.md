# Work Package 2: Validation, Provenance, and Migration

## Status

Implemented in the version 3.1 repository increment.

This work package adds reference resolution, EPL integrity validation, redaction helpers, copy-producing legacy migration previews, and transaction-like rollback for migration batches.

## Delivered

- Added `src/crisp_t/epl/validation.py` with:
  - `EplValidator`;
  - structured `ValidationIssue` and `ValidationReport` values;
  - duplicate artifact/link checks;
  - dangling and self-link checks;
  - responsibility and provenance checks;
  - evidence reference resolution checks;
  - missing evidence checks for active or validated inferences;
  - link-pair policy checks;
  - dependency and derivation cycle detection.
- Extended `src/crisp_t/epl/refs.py` with centralized reference resolution for:
  - EPL artifacts;
  - corpus documents;
  - DataFrame columns and rows;
  - corpus metadata paths;
  - legacy relationship values;
  - external references.
- Added `src/crisp_t/epl/migration.py` with:
  - `LegacyMigrator`;
  - deterministic migration previews;
  - document, metadata, and legacy relationship evidence adapters;
  - stable evidence IDs derived from source namespace, kind, and identifier;
  - copy-producing apply behavior;
  - rollback on invalid migration or validation failure;
  - append-only migration audit events;
  - sensitive parameter redaction helpers.
- Exported the new public API through `src/crisp_t/epl/__init__.py`.
- Added `tests/test_epl_wp2.py` for reference resolution, validation, migration, provenance redaction, and rollback behavior.

## Migration Behavior

The migration workflow has no destructive default:

1. `preview()` builds the proposed evidence state without changing the live corpus.
2. Preview output has deterministic artifact IDs and omits volatile timestamps from its artifact projection.
3. `apply()` rebuilds a copied EPL state.
4. Invalid legacy relationship rows abort before mutation.
5. The proposed state is installed temporarily only for validation.
6. Validation failure restores the exact original EPL state.
7. Legacy `metadata`, `relationships`, documents, DataFrame, and analytical graph fields are not rewritten or removed.

Migration creates evidence bundles only. It does not automatically turn topic, cluster, sentiment, numeric, or relationship outputs into propositions or inferences. That interpretation remains an explicit human or AI proposal step.

## Provenance and Integrity Assumptions

- `ArtifactReference.locator` is the stable user-facing source locator.
- Corpus document references resolve against `Corpus.documents`.
- DataFrame row references use integer row positions because the existing corpus JSON does not preserve a separate stable row identity.
- DataFrame column references resolve against the current column names.
- Metadata references support dot-separated nested keys and integer list indexes.
- External references are treated as identifiers rather than automatically verified resources.
- A SHA-256 field is retained, but on-demand digest computation is bounded in this package. A warning is returned when a hash exists and the source digest cannot be verified in the local reference context.
- Sensitive parameter keys containing password, secret, token, API key, authorization, or credential terms are replaced with `[REDACTED]`.

## Validation Scope

WP2 validates the following local conditions:

- Duplicate EPL artifact and link IDs.
- Dangling EPL links.
- Unsupported source/target link pairs.
- Missing responsible party or provenance actor.
- Unresolved evidence references.
- Missing evidence for active or validated inferences.
- Cycles in `DEPENDS_ON` and `DERIVED_FROM` paths.
- Invalid legacy relationship rows before migration.

The validator does not claim external evidence authenticity. Source digest verification remains a future expansion because 3.1 must preserve and report available hashes without pretending to recompute evidence that has no local materialization strategy.

## Final Assumptions Check

The implementation was checked against the real Corpus model and existing JSON persistence behavior:

- Legacy corpora still receive an empty EPL state.
- Existing metadata and relationships remain unchanged after migration.
- EPL evidence bundles survive normal Pydantic and `ReadData` JSON persistence.
- Migration preview is repeatable because IDs derive from source references and preview timestamps are excluded.
- Applying a valid migration appends migration audit events and increments EPL revision.
- Applying an invalid migration restores the previous EPL state.
- Datetime handling remains compatible with the existing JSON-mode writer introduced in Work Package 1.

## Verification

Combined WP1/WP2 compatibility run:

```text
uv run pytest tests/test_epl.py tests/test_epl_wp2.py tests/model/test_corpus.py tests/test_read_corpus_json.py -o addopts='' -q
```

Result: `26 passed`.

Package and focused-test lint:

```text
uv run ruff check src/crisp_t/epl tests/test_epl.py tests/test_epl_wp2.py
```

## Exit-Criteria Assessment

- Provenance and source-reference validation: implemented.
- On-demand integrity and stale reference checks: reference resolution and hash warnings implemented; full local digest computation is not claimed.
- Legacy relationship and analysis-output adapters: document, metadata, and relationship evidence bundles implemented.
- Dry-run preview and batch rollback: implemented.
- Redaction for tool parameters: implemented.
- Legacy graph and relationships remain unchanged: verified by migration tests.

## Remaining Work

Work Package 2 intentionally stops before:

- confidence computation;
- protected human decisions;
- NetworkX lineage graphs and structured queries;
- YAML projection;
- CLI and MCP EPL tools;
- migration of semantic findings into propositions or inferences.
