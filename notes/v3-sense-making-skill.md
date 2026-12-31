# V3 Sense-Making Skill Improvements

## Scope

This note records how the work packages 1-7 changed the CRISP-T agent skills from a pipeline for running analyses into a workflow for constructing and auditing mixed-data interpretations.

## Repository findings

Version 3.1 now provides the following implementation surfaces:

- `Corpus.epl`: typed EPL state on the saved corpus.
- `EplRegistry`: create, supersede, deprecate, and link artifacts with audit events.
- `EplValidator`: duplicate, dangling reference, link-pair, evidence, responsibility, and cycle checks.
- `LegacyMigrator`: copy-producing evidence migration with preview and rollback.
- `ConfidenceService`: transparent heuristic confidence and append-only history.
- `DecisionService`: human-only approval/rejection and version-aware decisions.
- `FeedbackMonitor`: deterministic confidence, alternative, and assumption drift warnings.
- `EplGraph`, `LineageQuery`, and graph exports: directed lineage and structured answers.
- `JointDisplayService`: safe materialization of bounded evidence streams.
- `YamlProjectSerializer`: explicit human-readable YAML projection and strict import.
- `crisp-epl`: CLI workflow for proposals, challenges, review, lineage, confidence, validation, YAML, and exports.
- MCP EPL tools: proposal, challenge, evidence, display, lineage, confidence, validation, and decision requests.

These modules make an interpretation traceable. The old skill workflow, which ended in findings and a report, did not use them and could therefore present a computational result as a qualitative conclusion.

## Web review findings

Web research shows that mixed-method sense-making is not merely the presentation of qualitative and numeric results together. It requires a declared integration purpose and an interpretable relation between the data streams.

The main integration patterns used in the revised skills are:

- convergence;
- complementarity;
- expansion;
- explanation;
- development;
- sampling;
- contradiction.

Mixed-method methodology also emphasizes that data sources, methods, and paradigms can be combined to answer a question whose components may not fit a monomethod design. Multiple perspectives can enrich or challenge an interpretation; convergence should not be assumed. The literature also treats meta-inference as an inference derived from integrating component inferences, rather than as a simple restatement of either data type.

Joint displays are especially relevant because they make the integration question visible. A joint display should place qualitative evidence and numeric evidence beside a comparison or meta-inference, preserve source or case alignment, and state what the comparison supports or leaves unresolved.

Relevant sources considered:

- Johnson, R. B., Onwuegbuzie, A. J., & Turner, L. A. (2007). Toward a Definition of Mixed Methods Research. _Journal of Mixed Methods Research_, 1(2), 112-133. https://doi.org/10.1177/1558689806298224
- Greene, J. C. (2007). _Mixed Methods in Social Inquiry_. Jossey-Bass.
- Creswell, J. W., & Plano Clark, V. L. (2018). _Designing and Conducting Mixed Methods Research_. Sage.
- Guetterman, T. C., Fetters, M. D., & Creswell, J. W. (2015). Integrating quantitative and qualitative results in health science mixed methods research through joint displays. _Annals of Family Medicine_, 13(6), 554-561. https://doi.org/10.1370/afm.1865
- Fetters, M. D., Curry, L. A., & Creswell, J. W. (2013). Achieving integration in mixed methods designs: principles and practices. _Health Services Research_, 48(6), 2134-2156. https://doi.org/10.1111/1475-6773.12117
- Wikipedia summary of mixed methods/multimethodology for an overview of paradigmatic pluralism, pragmatism, and methodological integration. https://en.wikipedia.org/wiki/Multimethodology

These sources informed the skill rules; they do not replace the selected discipline-specific methodology or local research ethics.

## Rationale for skill improvements

### 1. From staged computation to epistemic construction

The original skills began with methodology selection, then moved through import, text analysis, numeric analysis, linkage, visualization, and report writing. That remained useful for operating CRISP-T but did not force the agent to answer:

- What evidence supports a claim?
- What assumptions and methods produced it?
- What contradicts or qualifies it?
- Which human decision approved it?
- How did confidence change with evidence?
- Which source references are missing or stale?

The revised skills place these questions before reporting and use EPL artifacts to answer them.

### 2. From findings to typed inferences

A topic, cluster, sentiment label, coefficient, or theme is not automatically a finding or theory. It is a candidate output requiring provenance, contextual review, and an interpretive relation.

The revised skills require selected outputs to enter evidence or challenge structures. Only a bounded proposition or inference with support and alternatives becomes the target of confidence and human review.

### 3. From triangulation to integration status

Triangulation is more than side-by-side comparison. The revised skill requires the agent to label what the streams are doing: convergence, complementarity, expansion, explanation, development, sampling, contradiction, or unresolved evidence.

This prevents “agree/disagree” simplification and makes divergence a result that creates alternatives or challenges rather than an error to remove.

### 4. From static report confidence to append-only uncertainty

The original skills warned against treating frequency or significance as meaning. The EPL adds a persistent confidence history and a heuristic based on support, diversity, methods, quality, directness, contradiction, and missingness.

The revised skills direct agents to preserve unknown quality, inspect warning components, and never present the heuristic as a probability or external calibration.

### 5. From computational agency to explicit human agency

The original skills allowed agents to run analyses and construct summaries but did not distinguish proposal from approval.

The revised skills separate:

- AI/tool proposals;
- human review;
- version-aware decisions;
- protected activation or validation;
- append-only audit events.

MCP tools may propose and challenge but cannot approve. The CLI is the human decision boundary.

### 6. From disconnected outputs to joint displays and lineage

The revised skills make joint displays the integration primitive. They require source selectors, comparison dimensions, output fields, missing evidence, provenance, and responsible parties.

Lineage replaces memory-based reporting: `why`, `evidence`, `assumptions`, `contradictions`, `alternatives`, `impact`, and `history` become the checks before a claim is presented as theory.

### 7. From a linear checklist to a recursive loop

Sense-making is iterative. The revised skills use an EPL loop:

1. integration question;
2. evidence bundle;
3. proposition/inference;
4. challenge and alternatives;
5. joint display;
6. confidence and review;
7. lineage and theory path.

The loop may repeat after negative cases, missing evidence, a changed source, or a contradiction.

## Changes made to skills

- `crisp-cli/SKILL.md` now leads with epistemic mixed-data sense-making and points to the shared EPL reference.
- `crisp-mcp/SKILL.md` now leads with the same EPL sense-making paradigm and distinguishes MCP proposals from human approval.
- `crisp-cli/epistemic-sensemaking.md` provides co-located operational rules for integration status, joint displays, confidence, lineage, and human decisions.
- Both skills retain existing methodology-specific and computational guardrails, but subordinate them to evidence and interpretation artifacts.

## Remaining cautions

- EPL is not a substitute for qualitative methodology or numeric validity assessment.
- Joint displays do not guarantee integration; the agent must state the analytical relationship and limitation.
- Confidence is diagnostic and heuristic, not certainty.
- Human actors in the implementation are claimed identities until authenticated roles exist.
- Interactive graph visualization and semantic feedback analysis remain future work.

## Final design principle

The agent should not finish with “three themes and two correlations.” It should finish with a traceable reasoning record: assumptions and methods, source-linked evidence, an explicit integration status, a challenged and confidence-qualified inference, a human decision, and a lineage that can be re-examined.
