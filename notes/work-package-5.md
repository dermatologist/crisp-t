# Work Package 5: YAML Projection

## Status

Implemented in the version 3.1 repository increment.

This work package adds an editable YAML projection for the EPL state while preserving `corpus.json` as the normal runtime authority.

## Delivered

- Added `ruamel-yaml>=0.19.1` to the runtime dependencies.
- Added `src/crisp_t/epl/yaml_projection.py` with:
  - `YamlProjectSerializer`;
  - `YamlExportReport`;
  - `YamlImportReport`;
  - artifact-category export directories;
  - `links.yaml` export;
  - `policy.yaml` export;
  - strict batch YAML import;
  - duplicate artifact and link detection;
  - unknown-field rejection;
  - conflict reporting;
  - explicit replacement mode;
  - validator-backed rollback.
- Exported the WP5 API from `src/crisp_t/epl/__init__.py`.
- Added `tests/test_epl_wp5.py`.

## Projection Layout

Exports are written beneath:

```text
project/
  epl/
    assumptions/
    constructs/
    evidence/
    propositions/
    inferences/
    alternatives/
    joint_displays/
    theory_paths/
    agent_actions/
    decisions/
    links.yaml
    policy.yaml
```

Artifact files use deterministic names based on stable EPL IDs. Artifact records include `schema_version: "3.1"` and the discriminated artifact `type` field.

## Authority and Import Policy

`corpus.json` remains the runtime authority. YAML is never loaded silently during normal corpus initialization.

Import behavior:

1. Parse every projection file.
2. Validate supported schema versions.
3. Reject unknown artifact, link, or policy fields.
4. Reject duplicate artifact and link IDs.
5. Build a complete proposed EPL state in memory.
6. Run EPL integrity validation before installation.
7. Report existing-ID conflicts without changing live state by default.
8. Require `allow_replace=True` for differing existing artifacts.
9. Preserve existing audit events and roll back the live EPL state on validation failure.

A differing existing artifact is not silently overwritten.

## Conflict Semantics

Imports report conflicts as structured records containing:

- Artifact ID;
- Existing version;
- Incoming version;
- Resolution status.

Status values are:

- `identical`;
- `replace_requires_allow_replace`;
- `replace`.

Identical imports preserve the existing revision and state. Different imports fail by default. An allowed replacement requires the caller to supply `allow_replace=True`; the interactive decision policy remains the responsibility of the human workflow.

## Comments and Formatting

`ruamel.yaml` round-trip mode is used for loading and dumping. Existing artifact mappings are updated rather than replaced with plain Python dictionaries, allowing comments and key formatting to survive where Ruamel can preserve them.

This is best-effort, not a lossless YAML editor guarantee. Schema normalization or later-version migration may rewrite formatting and comments.

## Strict Schema Validation

WP5 rejects:

- Unsupported projection or state schema versions;
- Unknown artifact fields;
- Unknown link fields;
- Unknown policy fields;
- Duplicate artifact IDs across category directories;
- Duplicate link IDs;
- Invalid Pydantic artifact/link/policy values;
- EPL validation errors in the proposed batch.

Batch import is atomic from the caller's perspective: validation or parsing failures return a report and do not install the proposed state.

## Assumptions Verified

- The runtime dependency is added to both `pyproject.toml` and `uv.lock`.
- Exported files reload through Pydantic discriminated artifact models.
- Legacy corpora can export an empty EPL projection and import it without changing corpus metadata or documents.
- Duplicate IDs are detected before live state replacement.
- Unknown fields are rejected rather than silently ignored.
- Identical imports do not increment revision or alter state.
- Differing imports require explicit replacement permission.
- Import validates the complete proposed state before installation.
- Existing audit events survive successful and failed import operations.
- Comments survive a tested edit/import/re-export round trip where Ruamel can preserve them.

## Assumptions Deferred

- Human `Decision` creation for replacements is deferred to the interactive CLI workflow.
- Lossless comment preservation across arbitrary external YAML rewrites is not guaranteed.
- Migrations for future supported schema versions are not implemented.
- YAML schema localization or RDF/JSON-LD interoperability remains deferred.
- Conflict merging and partial field updates are not implemented.

## Verification

Combined WP1-WP5 suite:

```text
uv run pytest tests/test_epl.py tests/test_epl_wp2.py tests/test_epl_wp3.py tests/test_epl_wp4.py tests/test_epl_wp5.py tests/model/test_corpus.py tests/test_read_corpus_json.py -o addopts='' -q
```

Result: `50 passed`.

Package lint:

```text
uv run ruff check src/crisp_t/epl tests/test_epl.py tests/test_epl_wp2.py tests/test_epl_wp3.py tests/test_epl_wp4.py tests/test_epl_wp5.py
```

Result: all checks passed.

Dependency check:

```text
ruamel-yaml>=0.19.1
```

The package is present in `uv.lock`.

## Exit-Criteria Assessment

- YAML runtime dependency: implemented.
- Deterministic projection export: implemented.
- Duplicate and unknown-schema detection: implemented.
- Conflict reporting: implemented.
- Batch import rollback: implemented.
- Comment-preserving round-trip: tested at the artifact level.
- `corpus.json` remains authoritative: no silent YAML load path was added.
- Existing corpus metadata, relationships, and graphs remain separate: no existing graph or metadata code was changed.

## Remaining Work

Work Package 5 does not implement:

- the `crisp-epl` CLI entry point;
- MCP EPL tools;
- interactive human approval commands;
- future-schema migration automation;
- visual YAML editing;
- external qualitative-software importers.
