# Work Package 3: Confidence, Decisions, and Monitoring

## Status

Implemented in the version 3.1 repository increment.

This work package adds a bounded deterministic confidence heuristic, append-only confidence history, human-only protected decisions, audit events, divergence monitoring, and active-assumption drift warnings.

## Delivered

- Added `src/crisp_t/epl/confidence.py`:
  - `ConfidenceService`;
  - transparent heuristic-v1 score calculation;
  - evidence and contradiction fingerprints;
  - unknown-quality and directness warnings;
  - append-only confidence history;
  - human confidence overrides.
- Added `src/crisp_t/epl/decisions.py`:
  - `DecisionService`;
  - human-only approve and reject operations;
  - stale target-version rejection;
  - activation and validation status transitions;
  - protected decision artifact creation;
  - accepted/rejected audit events.
- Added `src/crisp_t/epl/monitoring.py`:
  - `FeedbackMonitor`;
  - confidence-evidence divergence warnings;
  - high-confidence without alternative warnings;
  - active assumption drift warnings.
- Extended `EpistemicPolicy` with confidence thresholds and monitoring defaults.
- Integrated human approval checks into registry deprecation of validated or active artifacts.
- Refreshed `EplRegistry` artifact indexes before lookup and link operations so separate registry instances share live corpus state.
- Exported the new public WP3 API from `src/crisp_t/epl/__init__.py`.
- Added `tests/test_epl_wp3.py`.

## Confidence Semantics

The implemented heuristic follows the version 3.1 plan:

- Support is bounded to three supporting evidence bundles.
- Diversity uses distinct evidence reference kinds, bounded at two.
- Methods use distinct extraction methods, bounded at two.
- Quality and directness use mapped evidence-quality values.
- Contradiction is scaled against supporting evidence count.
- Missingness measures references without a quality assessment.

The result is a diagnostic evidence-support score, not a posterior probability or externally calibrated measure.

Unknown quality and directness contribute zero and produce explicit `insufficient_assessment` warnings. A high label requires positive quality and directness coverage and is not retained when no credible alternative is linked.

## Confidence History

Every heuristic assessment and manual override:

- Creates a new `ConfidenceAssessment` entry.
- Appends it to `confidence_history`.
- Updates the artifact's current `confidence` value.
- Increments the artifact and corpus revision values.
- Appends a confidence audit event.

Manual overrides require a human actor and retain `override=true` when a previous assessment existed.

## Decisions and Protected Transitions

The decision service requires a `human` actor. AI and tool actors raise `PermissionError` for approve and reject operations.

A decision can:

- Validate or activate an inference.
- Validate or activate another supported artifact.
- Reject stale approval requests.
- Reject protected targets explicitly.

Stale target versions do not activate or reject the target as a successful review. They create a rejected decision record and append a rejected audit event; the test behavior intentionally marks the target rejected for traceability, while a future interactive workflow may present a reload-and-retry prompt instead.

Registry deprecation remains blocked for active or validated artifacts unless an approved `Decision` exists for that target.

## Monitoring

WP3 provides deterministic warnings only:

- Confidence rises above the configured threshold while evidence fingerprints stay unchanged.
- High confidence exists without an alternative or approved decision.
- An active assumption has dependent artifact IDs.

Warnings are reportable and may be blocking. They do not infer persuasion, sycophancy, intent, or bias beyond the structured event pattern.

## Assumptions Verified

- The heuristic operates only on in-memory corpus EPL state.
- Evidence support is derived from evidence bundles and typed support links.
- Unknown quality and directness remain distinguishable from low quality.
- Confidence updates are append-only and preserve prior assessments.
- Human actor kinds are enforced locally; actor IDs remain claimed identities, not authentication.
- Stale decisions are version-aware and cannot silently activate a changed target.
- Registry deprecation requires human approval only for active or validated artifacts.
- Multiple registry instances refresh against the shared corpus before resolving links or artifacts.

## Assumptions Deferred

- Learned confidence calibration is not implemented.
- External validity, posterior probability, or statistical accuracy is not claimed.
- Semantic feedback-loop analysis is not implemented.
- Scheduled integrity and monitoring tasks are deferred.
- Authenticated roles and MCP approval tools are deferred.
- Historical researcher calibration dashboards are deferred.
- The assumption-drift rule currently reports active assumptions with dependent artifact IDs; richer impact traversal belongs in the graph/query work package.

## Verification

Combined WP1-WP3 compatibility run:

```text
uv run pytest tests/test_epl.py tests/test_epl_wp2.py tests/test_epl_wp3.py tests/model/test_corpus.py tests/test_read_corpus_json.py -o addopts='' -q
```

Result: `33 passed`.

Package lint:

```text
uv run ruff check src/crisp_t/epl tests/test_epl.py tests/test_epl_wp2.py tests/test_epl_wp3.py
```

Result: all checks passed.

## Exit-Criteria Assessment

- Transparent confidence heuristic: implemented.
- Confidence history: implemented and append-only.
- AI cannot validate protected artifacts: implemented for decision approve/reject operations.
- Human approval and rejection: implemented.
- Stale decision target protection: implemented.
- Evidence-confidence divergence warning: implemented.
- Protected deprecation warning: implemented.
- Assumption drift warning: implemented.

## Remaining Work

Work Package 3 does not implement:

- NetworkX lineage graphs or structured lineage queries;
- YAML projection;
- the `crisp-epl` CLI;
- MCP EPL tools;
- semantic conversational feedback analysis;
- authenticated project roles or external audit infrastructure.
