# Work Package 1: Schema and Registry

## Status

Implemented in the version 3.1 repository increment.

This work package establishes the typed EPL schema, stable references, corpus integration, registry mutations, audit events, and JSON persistence foundation. Migration, YAML, graph queries, confidence calculation, and human decision workflows remain in later work packages.

## Delivered

- Added `src/crisp_t/epl/` with:
  - `models.py` for EPL enums, base and typed artifact models, links, policy, audit events, and epistemic state.
  - `refs.py` for stable artifact references and reference parsing.
  - `registry.py` for corpus-owned artifact creation, lookup, supersession, deprecation, linking, revision tracking, and audit appends.
  - `serialization.py` for typed JSON state conversion.
  - `__init__.py` for the public EPL API.
- Added `Corpus.epl` with `EpistemicState` as a default value.
- Added discriminated Pydantic artifact models for assumptions, constructs, evidence bundles, propositions, inferences, alternatives, joint displays, theory paths, agent actions, and decisions.
- Added stable ID prefixes for registry-created artifacts.
- Added append-only audit events for create, supersede, deprecate, and link operations.
- Added duplicate artifact/link validation and dangling/self-link rejection.
- Updated `ReadData.write_corpus_to_json` to use Pydantic JSON mode so EPL datetime values serialize as ISO-8601 strings.
- Added focused tests in `tests/test_epl.py`.

## Assumptions Verified

1. Existing corpora without an `epl` field remain valid. Pydantic constructs an empty `EpistemicState`.
2. Existing `Corpus.metadata`, legacy relationships, and analytical graph behavior are additive and unchanged.
3. `corpus.json` remains the runtime authority. The DataFrame and visualization fields keep their existing persistence exclusions.
4. EPL timestamps serialize in UTC ISO-8601 form and reload into Pydantic datetime values.
5. Registry mutations increment `EpistemicState.revision` and artifact versions where a new artifact version is produced.
6. Repeated registry creation uses stable, deterministic prefix sequences within the current in-memory state.
7. The Pydantic union uses the artifact `type` field as a discriminator for JSON round-trips.
8. Actor and responsibility fields are structured claims, not authentication or authorization. No approval security is implemented in this work package.

## Assumptions Deferred

- Deterministic ID reuse after a corpus is imported or merged is not yet implemented.
- Structured link endpoint type compatibility is deferred to validation work.
- Confidence computation is represented only as the future-ready data model and policy shell.
- Protected human transitions, decision enforcement, and AI approval restrictions are deferred to Work Package 3.
- Migration adapters, YAML import/export, graph adapters, and lineage queries are deferred to later work packages.
- The registry does not yet perform transactional bulk import or rollback.

## Validation

Red state established by:

```text
uv run pytest tests/test_epl.py -q
```

The initial run failed because `src.crisp_t.epl` did not exist.

Green compatibility run:

```text
uv run pytest tests/test_epl.py tests/model/test_corpus.py tests/test_read_corpus_json.py -o addopts='' -q
```

Result: `19 passed`.

The persistence check creates a corpus, writes it through `ReadData.write_corpus_to_json`, reads it through `ReadData.read_corpus_from_json`, and verifies that the EPL inference artifact is restored.

## Exit-Criteria Assessment

- Old corpus tests pass: verified.
- A corpus with multiple EPL artifact types round-trips through JSON: verified.
- Legacy metadata and relationships remain unchanged: integration is additive; existing corpus tests pass.
- Existing graph generation is untouched: no analytical graph code or `metadata["graph"]` behavior was changed.

## Final Assumptions Check

Before calling Work Package 1 complete, the implementation was checked against the repository's real persistence path, not only direct Pydantic model construction. This exposed and fixed JSON-mode datetime serialization in `ReadData`. No existing graph or relationship fields were modified.
