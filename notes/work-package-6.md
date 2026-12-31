# Work Package 6: CLI and MCP

## Status

Implemented in the version 3.1 repository increment.

This work package adds the focused `crisp-epl` Click command group and an EPL-specific MCP tool module. It keeps protected human approval outside MCP while allowing proposal, challenge, evidence, lineage, confidence, validation, and decision-request operations.

## Delivered

- Registered `crisp-epl = "crisp_t.epl.cli:cli"` in `pyproject.toml`.
- Added `src/crisp_t/epl/cli.py` with the version 3.1 EPL command surface.
- Added `src/crisp_t/mcp/tools/epl_tools.py` with typed EPL proposal and inspection tools.
- Registered EPL tools in `src/crisp_t/mcp/tools/__init__.py` discovery and dispatch.
- Added `tests/test_epl_wp6.py`.

## CLI Commands

The installed command group exposes:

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

All commands use `--inp` for corpus loading. Machine-readable JSON output is available through the group-level `--format json` option. Write operations accept `--save`; no write silently persists unless a save path is supplied.

Protected human operations require `--actor` or `CRISP_T_ACTOR` and use `DecisionService`. CLI actor strings are traceability claims, not authentication.

## MCP Tools

Registered tools include:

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

MCP tools do not expose `approve` or `reject` operations. `request_decision` creates no decision artifact or status transition; it reports a pending human decision.

MCP mutations use the same `Corpus.epl` state and registry APIs as Python callers. MCP persistence remains caller-controlled, matching existing server behavior: tool calls mutate the loaded in-memory corpus but persist only when `save_corpus` is invoked by the caller.

## Actor and Responsibility Behavior

- CLI mutations require explicit human actor provenance for write operations.
- MCP mutations accept an explicit `actor_id` and default to an AI actor kind unless `actor_kind` is supplied.
- Agent and tool actors may propose and challenge but cannot approve or reject protected transitions.
- MCP responses expose proposal state and warnings but do not impersonate a human decision.

## Assumptions Verified

- The installed `crisp-epl --help` exposes the complete Click command group.
- CLI corpus loading uses the existing directory-oriented `ReadData` JSON path.
- JSON corpus persistence continues to preserve EPL state.
- CLI proposal operations create registry audit events and artifact revisions.
- CLI approval/rejection calls `DecisionService` and therefore enforce human actor and stale-version checks.
- MCP proposal tools add artifacts to the loaded corpus in memory.
- MCP `request_decision` performs no approval or target mutation.
- MCP `approve` and `reject` names are absent from tool discovery.
- EPL tools are discoverable through the existing MCP aggregator.

## Assumptions Deferred

- Interactive in-place confirmation for `--save` is not implemented as a separate prompt.
- MCP resources for EPL summaries remain optional and are deferred.
- Authenticated MCP identity and authorization are not implemented.
- CLI and MCP exact audit equality is implemented through shared services but is not tested as a full cross-interface workflow in this package.
- CLI `init` only initializes the existing loaded state; it does not create a new corpus file outside existing corpus conventions.

## Verification

Focused WP6 suite:

```text
uv run pytest tests/test_epl_wp6.py -o addopts='' -q
```

Result: `8 passed`.

Entry-point check:

```text
uv run crisp-epl --help
```

The command output lists all EPL CLI commands.

Lint:

```text
uv run ruff check src/crisp_t/epl src/crisp_t/mcp/tools/epl_tools.py src/crisp_t/mcp/tools/__init__.py tests/test_epl_wp6.py
```

Result: all checks passed.

## Exit-Criteria Assessment

- Separate `crisp-epl` entry point: implemented and installed.
- CLI actor handling: implemented.
- Machine-readable errors and JSON output: implemented.
- Protected human approval/rejection: restricted to CLI `DecisionService` workflows.
- MCP proposal/challenge tools: implemented.
- MCP approval/rejection tools: intentionally absent.
- MCP tool registration: implemented in the existing aggregator.
- Shared Python/CLI/MCP state services: implemented through `EplRegistry`, `EplValidator`, confidence, decision, lineage, and migration classes.

## Remaining Work

Work Package 6 does not implement:

- MCP resources for EPL summaries;
- authenticated MCP actor identity;
- automatic save through MCP mutation tools;
- interactive CLI prompts for every write operation;
- complete cross-interface integration snapshots;
- Work Package 7 documentation and compatibility consolidation.
