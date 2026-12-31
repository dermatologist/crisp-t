# CRISP-T Prioritized Improvement Plan

This plan is based on the current implementation and tests. Preserve the project's human-review boundary: computational outputs are proposals, and mixed-data integration must retain source, unit-of-analysis, and linkage context.

## P0: Critical Fixes

### [P0-1] Stop treating separately embedded text and numeric data as comparable evidence

**Target files**
- `/home/runner/work/crisp-t/crisp-t/src/crisp_t/embedding_linker.py`: `EmbeddingLinker.compute_similarity_matrix` (around lines 190–247), `link_by_embedding_similarity` (250–320), `_get_text_embeddings` (82–131).
- `/home/runner/work/crisp-t/crisp-t/tests/test_embedding_linker.py`: similarity and link behavior tests.
- `/home/runner/work/crisp-t/crisp-t/docs/SEMANTIC_SEARCH.md` and `/home/runner/work/crisp-t/crisp-t/notes/EMBEDDING_LINKING.md`: describe supported interpretation and limitations.

**Context & rationale**
Text and numeric embeddings are currently reduced with independently fitted PCA transformations, then compared using cosine similarity or Euclidean distance. Equal output dimensions do not make the independently learned axes comparable; the resulting nearest-neighbor links can therefore look quantitative while lacking a defensible shared semantic space. Existing tests check matrix shape and score range, not whether links recover known, valid relationships. The embedding API also exposes a `threshold` described as 0–1 even though cosine similarity may be negative.

**Implementation steps**
1. Treat the current method as experimental and prevent its links from being presented as validated evidence until a shared-space method is established.
2. Evaluate defensible alternatives: explicit ID/time/case linkage as the preferred baseline; or a jointly trained/paired multimodal projection with documented assumptions and held-out validation.
3. If a validated method is implemented, make its model, preprocessing, feature selection, and threshold explicit; validate `top_k`, threshold bounds, empty inputs, and score semantics.
4. Mark generated links as proposals with method/version and validation metadata; do not silently promote them to EPL support or human-approved findings.
5. Replace shape-only tests with synthetic paired data, shuffled/unpaired controls, negative-score cases, and tests that reject unsupported configurations.

**Verification**
- `uv run python -m pytest /home/runner/work/crisp-t/crisp-t/tests/test_embedding_linker.py -q`
- `uv run python -m pytest /home/runner/work/crisp-t/crisp-t/tests/test_epl.py /home/runner/work/crisp-t/crisp-t/tests/test_epl_wp*.py -q`

### [P0-2] Preserve document-to-row identity through import, persistence, and linking

**Target files**
- `/home/runner/work/crisp-t/crisp-t/src/crisp_t/read_data.py`: `read_csv_to_corpus` (364 onward; `create_document` around 472 onward; threaded `as_completed` collection around 530 onward), `write_corpus_to_json` (264 onward), `read_corpus_from_json` (302 onward).
- `/home/runner/work/crisp-t/crisp-t/src/crisp_t/embedding_linker.py`: `_get_text_embeddings` (82–131) and `link_by_embedding_similarity` (250–320).
- `/home/runner/work/crisp-t/crisp-t/src/crisp_t/model/corpus.py`: document lookup and ID helpers (303–325).
- `/home/runner/work/crisp-t/crisp-t/tests/test_read_data.py`, `/home/runner/work/crisp-t/crisp-t/tests/test_read_corpus_json.py`, `/home/runner/work/crisp-t/crisp-t/tests/test_embedding_linker.py`.

**Context & rationale**
For CSVs with at least ten rows, document creation results are collected in completion order, while the DataFrame retains input order. Documents do retain their source row in metadata, but the linker associates text embeddings to documents by list position; ChromaDB-returned IDs are stored but not used to establish that association. CSV persistence also omits the DataFrame index (`index=False`), so row identity can change after reload. These paths can produce incorrect cross-modal matches without an obvious failure.

**Implementation steps**
1. Define one stable, documented row/document key and use it consistently during CSV import, corpus serialization, and analysis.
2. Preserve deterministic document order, or make every operation join by stable IDs rather than relying on list position.
3. Persist and restore DataFrame row identifiers, including non-default indexes; detect duplicate or missing keys and return an actionable validation error.
4. Map retrieved text embeddings back to document IDs before constructing similarity rows; map numeric matches back through the preserved row key.
5. Add regression tests with more than ten rows, deliberately shuffled embedding results, non-default indexes, missing/duplicate IDs, and a save/load round trip.

**Verification**
- `uv run python -m pytest /home/runner/work/crisp-t/crisp-t/tests/test_read_data.py /home/runner/work/crisp-t/crisp-t/tests/test_read_corpus_json.py /home/runner/work/crisp-t/crisp-t/tests/test_embedding_linker.py -q`
- `uv run python -m pytest /home/runner/work/crisp-t/crisp-t/tests -q`

### [P0-3] Put a safe execution boundary around the Web UI

**Target files**
- `/home/runner/work/crisp-t/crisp-t/src/crisp_t/ui/server.py`: `execute_crisp_command` (around lines 56–107), `create_copilot_session` and `PermissionHandler.approve_all` (around 110–180), session routes (268–357), `start_server` (363 onward).
- `/home/runner/work/crisp-t/crisp-t/tests/test_ui.py`.
- `/home/runner/work/crisp-t/crisp-t/docs/ui.md` and `/home/runner/work/crisp-t/crisp-t/docs/UI_QUICKSTART.md`.

**Context & rationale**
The server exposes session-creation, message, and destruction routes without authentication. It defaults to loopback, but supports binding to another host; a remotely reachable instance can invoke a CLI tool with caller-controlled arguments, and Copilot permissions are configured to approve all. The command is passed as an argument list rather than through a shell, but that alone does not constrain file access or destructive CLI options.

**Implementation steps**
1. Define and enforce a secure deployment mode: require authentication for non-loopback binding, and reject unsafe configuration at startup rather than relying on warnings.
2. Replace blanket tool permission approval with scoped/interactive permission handling and explicit user confirmation for state-changing operations.
3. Replace free-form CLI arguments with structured, command-specific schemas and allowlisted options; constrain input/output paths to the configured workspace.
4. Validate request JSON, session IDs, models, and provider settings; add request/session limits and reliable cleanup on failed session creation or shutdown.
5. Add tests for unauthorized access, remote-bind configuration, disallowed options/path traversal, permission denial, and session cleanup; document the trust boundary.

**Verification**
- `uv run python -m pytest /home/runner/work/crisp-t/crisp-t/tests/test_ui.py -q`
- `uv run python -m pytest /home/runner/work/crisp-t/crisp-t/tests -q`

## P1: Core Improvements & Research Upgrades

### [P1-1] Make source import bounded and failures visible

**Target files**
- `/home/runner/work/crisp-t/crisp-t/src/crisp_t/read_data.py`: `read_source` (577 onward; URL handling around 602 onward).
- `/home/runner/work/crisp-t/crisp-t/src/crisp_t/helpers/initializer.py`: `initialize_corpus` (around lines 21–80).
- `/home/runner/work/crisp-t/crisp-t/tests/test_read_data.py`, `/home/runner/work/crisp-t/crisp-t/tests/test_cli_read_source.py`, `/home/runner/work/crisp-t/crisp-t/tests/helpers/test_helpers.py`.

**Context & rationale**
URL import calls `requests.get(source)` without a timeout or response-size limit, and only creates a document when the status is exactly 200. Separately, `initialize_corpus` catches broad source errors and returns `None`, making an actual load failure look like an absent corpus. This can hang callers, consume unbounded memory, or hide actionable network/parse failures.

**Implementation steps**
1. Add documented connect/read timeouts and a configurable maximum response size; stream bounded content where appropriate.
2. Use standard HTTP success/error handling and reject unsupported content types or empty responses with contextual errors.
3. Propagate expected input failures to the CLI/MCP boundary with their causes; distinguish “no input supplied” from “input could not be read.”
4. Add mocked tests for timeout, oversized response, non-success status, invalid content, and CLI-visible failure text/exit status.

**Verification**
- `uv run python -m pytest /home/runner/work/crisp-t/crisp-t/tests/test_read_data.py /home/runner/work/crisp-t/crisp-t/tests/test_cli_read_source.py /home/runner/work/crisp-t/crisp-t/tests/helpers/test_helpers.py -q`
- `uv run python -m pytest /home/runner/work/crisp-t/crisp-t/tests -q`

### [P1-2] Scope MCP corpus and analyzer state to the active client

**Target files**
- `/home/runner/work/crisp-t/crisp-t/src/crisp_t/mcp/server.py`: module globals (55–59), `_init_corpus` (62–96), `handle_call_tool` (153–180).
- `/home/runner/work/crisp-t/crisp-t/src/crisp_t/mcp/tools/corpus_management.py`: `load_corpus` handling.
- `/home/runner/work/crisp-t/crisp-t/tests/mcp/test_server.py`, `/home/runner/work/crisp-t/crisp-t/tests/mcp/test_tool_modules.py`.

**Context & rationale**
One mutable corpus and analyzer set is stored in module globals and passed to every tool call. Loading a text-only corpus does not clear a previously populated CSV analyzer, and interleaved clients can observe or mutate each other's data. The current tests also set globals directly, reinforcing singleton behavior.

**Implementation steps**
1. Identify MCP SDK session/request context support and define an explicit state owner for corpus plus all dependent analyzers.
2. Rebuild or clear every analyzer atomically whenever a corpus is loaded, including transitions from tabular to text-only data.
3. Ensure errors during loading leave the prior state unchanged or reset it consistently; do not partially replace shared state.
4. Add tests for repeated corpus switching, failed loads, and independent/interleaved sessions; retain a compatibility path only if the protocol requires a single-client server.

**Verification**
- `uv run python -m pytest /home/runner/work/crisp-t/crisp-t/tests/mcp -q`
- `uv run python -m pytest /home/runner/work/crisp-t/crisp-t/tests -q`

### [P1-3] Align confidence policy with its declared settings and evidence semantics

**Target files**
- `/home/runner/work/crisp-t/crisp-t/src/crisp_t/epl/confidence.py`: `_quality_components` (98–156), `assess` (158–252), `set_manual` (253 onward).
- `/home/runner/work/crisp-t/crisp-t/src/crisp_t/epl/models.py`: `EpistemicPolicy` defaults and fields (295–315).
- `/home/runner/work/crisp-t/crisp-t/src/crisp_t/epl/monitoring.py`: confidence-change warnings (82–110).
- `/home/runner/work/crisp-t/crisp-t/tests/test_epl.py`, `/home/runner/work/crisp-t/crisp-t/tests/test_epl_wp*.py`, `/home/runner/work/crisp-t/crisp-t/docs/EPL.md`.

**Context & rationale**
Confidence is correctly documented as a heuristic rather than a probability, but its score depends on defaults and assumptions that need sensitivity and domain review. `EpistemicPolicy` declares minimum methods and alternatives for high confidence, while `ConfidenceService.assess` uses hardcoded divisors and a hardcoded alternative gate instead of those policy values. `set_manual` hashes an empty contradiction list rather than the artifact's current contradictions, so its snapshot can misrepresent the record.

**Implementation steps**
1. Define and document the intended unit of evidence (bundle, source, method, or independent study); prevent duplicated/correlated references from inflating support.
2. Use and validate all relevant policy fields consistently; reject invalid weights/thresholds and record the policy/method version used for each assessment.
3. Compute manual and automatic evidence/contradiction snapshots from the same canonical functions.
4. Add sensitivity tests for duplicated sources, missing quality, contradictions, method/source diversity, policy overrides, and stale snapshots.
5. Keep numeric scores explicitly diagnostic; document calibration limits and require human interpretation rather than relabeling the heuristic as statistical confidence.

**Verification**
- `uv run python -m pytest /home/runner/work/crisp-t/crisp-t/tests/test_epl.py /home/runner/work/crisp-t/crisp-t/tests/test_epl_wp*.py -q`
- `uv run mkdocs build -s`

### [P1-4] Make joint displays case-aligned and explicit about integration

**Target files**
- `/home/runner/work/crisp-t/crisp-t/src/crisp_t/epl/joint_display.py`: `JointDisplayService.materialize` (25 onward; dataframe stream materialization around 75–150).
- `/home/runner/work/crisp-t/crisp-t/src/crisp_t/epl/models.py`: `JointDisplayEvidenceStream`, `JointDisplayMaterialization`, and `JointDisplay` (160–230).
- `/home/runner/work/crisp-t/crisp-t/tests/test_epl_wp*.py`, `/home/runner/work/crisp-t/crisp-t/docs/EPL.md`, `/home/runner/work/crisp-t/crisp-t/notes/v3-sense-making-skill.md`.

**Context & rationale**
The materializer resolves text and numeric streams separately, truncates displayed row records to ten, and reports aggregate statistics without joining qualitative and numeric records by a declared case key. It can therefore provide a display without establishing that the streams refer to the same unit or sample. Mixed-method guidance in `/home/runner/work/crisp-t/crisp-t/notes/v3-sense-making-skill.md` calls for source/case alignment and explicit integration status; the feature should operationalize that guardrail.

**Implementation steps**
1. Extend display configuration to declare unit of analysis, join key/linkage rule, comparison dimensions, and treatment of unmatched or repeated records.
2. Materialize aligned case-level records when keys are available; otherwise label streams as unpaired and prevent unsupported case-level inference.
3. Report denominators, matched/unmatched counts, missingness, truncation, and aggregation choices; preserve source references for each displayed value.
4. Keep integration status (e.g. convergence, complementarity, divergence, expansion, unresolved) as a human-reviewed interpretation, not an automatically inferred result.
5. Add tests for one-to-one, one-to-many, missing-key, duplicate-key, unpaired, and truncated data, plus examples explaining what each status does and does not support.

**Verification**
- `uv run python -m pytest /home/runner/work/crisp-t/crisp-t/tests/test_epl.py /home/runner/work/crisp-t/crisp-t/tests/test_epl_wp*.py -q`
- `uv run mkdocs build -s`

## P2: Feature & UX Enhancements

### [P2-1] Exercise the declared Python support matrix and remove permanently skipped coverage

**Target files**
- `/home/runner/work/crisp-t/crisp-t/.github/workflows/pr.yml`: Python matrix (around lines 12–18).
- `/home/runner/work/crisp-t/crisp-t/.github/workflows/pytest.yml`: scheduled OS/Python matrix (around lines 10–19).
- `/home/runner/work/crisp-t/crisp-t/tests/test_cli.py`: `test_cli_ml_functionality` (around line 79).
- `/home/runner/work/crisp-t/crisp-t/tests/conftest.py`: autouse fixture (57–65).
- `/home/runner/work/crisp-t/crisp-t/pyproject.toml`: Python support declaration (8–15).

**Context & rationale**
The package declares Python 3.11 and 3.12 support, but PR CI tests only 3.11. An ML CLI test is permanently skipped with `skipif(True)` even though CI setup installs extras, and an autouse fixture loads/prints a corpus for every test. Together these leave compatibility and optional-feature regressions undetected while adding unnecessary test work and output.

**Implementation steps**
1. Add Python 3.12 to PR CI and decide whether additional versions/platforms are supported based on dependency availability.
2. Replace the unconditional ML skip with dependency-aware success and missing-extra tests.
3. Remove the global autouse corpus fixture or scope it only to tests that use it.
4. Ensure CI checks docs/build and dependency-lock consistency through existing project commands, without relying on auto-fix checks to silently modify files.

**Verification**
- `uv run --python 3.12 python -m pytest /home/runner/work/crisp-t/crisp-t/tests -q`
- `uv run python -m pytest /home/runner/work/crisp-t/crisp-t/tests/test_cli.py -q`
- `uv run mkdocs build -s`

### [P2-2] Provide reproducible mixed-data CLI and MCP onboarding

**Target files**
- `/home/runner/work/crisp-t/crisp-t/README.md`: quick start (16–18) and CLI/MCP sections.
- `/home/runner/work/crisp-t/crisp-t/docs/MCP_SERVER.md`: `load_corpus` (85 onward), linkage tools, and example workflow (555 onward).
- `/home/runner/work/crisp-t/crisp-t/docs/cheatsheet.md`: CSV import examples (around 228–263).
- `/home/runner/work/crisp-t/crisp-t/src/crisp_t/mcp/tools/corpus_management.py`: `load_corpus` schema and behavior (22–50).
- `/home/runner/work/crisp-t/crisp-t/src/crisp_t/cli.py`: import options (73 onward).

**Context & rationale**
The README quick start asks users to import a CSV from `./downloads` through a skill but gives no direct CLI alternative or concrete alignment check. MCP docs describe `inp` and `source` as optional without clearly documenting missing/both-argument behavior, and the example workflow does not show how to verify row/document linkage before interpretation.

**Implementation steps**
1. Add a runnable direct CLI route beside the skill-based quick start, including corpus output and a check that text documents and numeric rows were retained.
2. Explain CSV text-column selection, stable row/document identifiers, missing text/numeric handling, and how users can inspect alignment.
3. Document MCP `load_corpus`'s mutually exclusive inputs, supported file/folder forms, failure behavior, and recovery steps.
4. Add a compact end-to-end MCP mixed-data example: load, inspect, check linkage/sample coverage, analyze each stream, create an integration display, record limitations, and save.
5. Confirm every documented tool name and option against the current server definitions.

**Verification**
- `uv run mkdocs build -s`
- `uv run python -m pytest /home/runner/work/crisp-t/crisp-t/tests/test_cli_read_source.py /home/runner/work/crisp-t/crisp-t/tests/mcp/test_server.py -q`

### [P2-3] Reduce mandatory install weight and verify the minimal package surface

**Target files**
- `/home/runner/work/crisp-t/crisp-t/pyproject.toml`: core dependencies (21–41) and optional extras (93–96).
- `/home/runner/work/crisp-t/crisp-t/uv.lock`.
- `/home/runner/work/crisp-t/crisp-t/src/crisp_t/__init__.py`, `/home/runner/work/crisp-t/crisp-t/src/crisp_t/mcp/tools/__init__.py`, and feature import boundaries.
- `/home/runner/work/crisp-t/crisp-t/tests/test_partial_import.py`.

**Context & rationale**
The base install includes heavyweight NLP, vector-store, plotting, and visualization packages, while only ML, XGBoost, and Copilot are optional. This increases installation size and makes basic corpus workflows more sensitive to native/platform-specific dependencies. Partial-import tests already provide a starting point for validating optional feature boundaries.

**Implementation steps**
1. Map each dependency to the feature/API that imports it and distinguish core corpus functionality from optional analysis, vector search, visualization, and UI features.
2. Propose a backwards-compatible extras layout; preserve useful existing extras and issue clear feature-specific errors when an optional dependency is absent.
3. Update package metadata and lockfile with the package manager; keep supported CLI entry points importable in the minimal install.
4. Expand partial-import and clean-environment smoke tests; document which extras enable each feature.

**Verification**
- `uv lock --locked`
- `uv build`
- `uv run python -m pytest /home/runner/work/crisp-t/crisp-t/tests/test_partial_import.py /home/runner/work/crisp-t/crisp-t/tests/mcp/test_structure.py -q`

### [P2-4] Simplify corpus lookup and make CLI growth safer

**Target files**
- `/home/runner/work/crisp-t/crisp-t/src/crisp_t/model/corpus.py`: `get_all_document_ids` and `get_document_by_id` (303–325).
- `/home/runner/work/crisp-t/crisp-t/src/crisp_t/read_data.py`: `get_document_by_id` (234–262).
- `/home/runner/work/crisp-t/crisp-t/src/crisp_t/cli.py`: `main` (274 onward, through the analysis handlers near the end of the module).
- `/home/runner/work/crisp-t/crisp-t/tests/test_read_data.py`, `/home/runner/work/crisp-t/crisp-t/tests/test_cli.py`, and CLI-specific test files.

**Context & rationale**
Corpus lookups are repeated linear scans; `ReadData.get_document_by_id` creates a thread-pool future per document for a trivial equality check on larger corpora. The main Click command also owns many import, analysis, reporting, and error-handling paths, making changes difficult to isolate and test.

**Implementation steps**
1. Measure lookup cost on representative corpus sizes; remove per-document thread scheduling for simple lookups.
2. If repeated lookup is a real bottleneck, add an ID index with explicit rebuild/invalidation behavior for load, add, remove, and document replacement operations.
3. Split CLI operations into cohesive Click command groups/helpers while preserving existing command names and option compatibility.
4. Add tests for duplicate IDs, index invalidation, import errors, and old CLI invocations; avoid unrelated behavior changes.

**Verification**
- `uv run python -m pytest /home/runner/work/crisp-t/crisp-t/tests/test_read_data.py /home/runner/work/crisp-t/crisp-t/tests/test_cli.py /home/runner/work/crisp-t/crisp-t/tests/test_cli_filters.py /home/runner/work/crisp-t/crisp-t/tests/test_cli_read_source.py -q`
- `uv run python -m pytest /home/runner/work/crisp-t/crisp-t/tests -q`
