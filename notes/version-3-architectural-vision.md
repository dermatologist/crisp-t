# CRISP-T Phase 2 Blueprint: Epistemic Provenance Layer (EPL)

## Repository-Specific Implementation Blueprint

### Purpose
This document extends the EPL vision into an implementation-ready blueprint suitable for an AI coding agent working directly on the CRISP-T repository.

---

# 1. Architectural Goal

Transform CRISP-T from:

Data -> Analysis -> Findings

into:

Assumptions -> Methods -> Evidence -> Findings -> Inferences -> Theory

while preserving existing analytical workflows.

---

# 2. Key Deliverables

1. Epistemic Provenance Layer (EPL)
2. Theoretical Lineage Graph (TLG)
3. YAML/JSON dual-native artifact model
4. Executable Joint Displays
5. Agent-supported theory construction
6. Full provenance and audit trails

---

# 3. Repository Refactoring Strategy

## Existing Layer

Keep existing:

- Corpus
- Documents
- Topics
- Findings
- Visualizations
- Models

## New Layer

Add:

crisp/
  provenance/
  theory/
  lineage/
  joint_displays/
  serialization/

---

# 4. Canonical Domain Model

All artifacts inherit from BaseArtifact.

Core fields:

- id
- title
- description
- status
- provenance
- created_by
- timestamps
- links

New objects:

- Assumption
- Construct
- Proposition
- Inference
- AlternativeExplanation
- EvidenceBundle
- JointDisplay
- TheoryPath
- AgentAction
- Decision

---

# 5. YAML/JSON Architecture

Goal:

Researchers edit YAML.
Agents consume JSON.
System supports both.

Implementation:

Pydantic models

YAML <-> Pydantic <-> JSON

Suggested libraries:

- pydantic
- ruamel.yaml

Advantages:

- comments preserved
- deterministic formatting
- schema validation

---

# 6. Artifact Folder Structure

project/
  assumptions/
  inferences/
  joint_displays/
  theory_paths/
  constructs/

Example:

assumptions/
  ASSUMP-001.yaml

inferences/
  INF-002.yaml

---

# 7. Example Inference YAML

```yaml
inference:
  id: INF-001
  title: Communication Influences Risk Understanding

  statement: >
    Communication style shapes
    how patients understand risk.

  supported_by:
    - THM-001
    - CLSTR-002

  alternatives:
    - ALT-001

  confidence: moderate
```

---

# 8. Theoretical Lineage Graph

Represent all objects as graph nodes.

Node types:

- ASSUMPTION
- FINDING
- THEME
- INFERENCE
- CONSTRUCT
- THEORY

Edge types:

- SUPPORTS
- CONTRADICTS
- DERIVED_FROM
- DEPENDS_ON
- REFINES

Phase 1 implementation:

NetworkX.

Future:

Neo4j adapter.

---

# 9. Query Engine

Example questions:

Why do we believe INF-001?

What assumptions support THM-001?

What contradicts PROP-003?

Graph queries traverse lineage.

---

# 10. Executable Joint Displays

Joint displays become stored reasoning objects.

Example:

```yaml
joint_display:
  id: JD-001

  question: >
    How do patients interpret risk?

  evidence_streams:

    qualitative:
      - THM-001

    quantitative:
      - CLSTR-002

  meta_inference: INF-001
```

---

# 11. Agent Framework Extensions

New reasoning tools:

- propose_assumption
- propose_inference
- challenge_inference
- generate_joint_display
- trace_lineage
- detect_assumption_drift
- build_theory_path

All agent actions recorded.

---

# 12. Provenance Schema

Every object contains provenance.

Example:

```yaml
provenance:

  created_by:
    human: researcher

  ai_contributors:
    - gpt

  source_artifacts:
    - THM-001
```

---

# 13. Confidence Tracking

Store confidence history.

Avoid single static confidence values.

Allows theory maturation.

---

# 14. Migration Plan

Phase 1

Add schemas.

Phase 2

Generate EPL objects from existing outputs.

Phase 3

YAML editing.

Phase 4

Graph reasoning.

Phase 5

Agent-driven theory construction.

---

# 15. Repository Impact Analysis

Low-risk:

- serializers
- schemas
- graph layer

Medium-risk:

- artifact registry
- lineage APIs

High-impact:

- UI integration
- agent workflows

---

# 16. Acceptance Tests

Must answer:

- Why do we believe this?
- What evidence supports this?
- What challenges this conclusion?
- Which assumptions were used?

---

# 17. Research Contributions

1. Epistemic Provenance Layer
2. Executable Joint Displays
3. Theory Lineage Graphs
4. Human-AI Theory Co-construction
5. Machine-readable and human-readable inference artifacts

---

# Final Recommendation

Implement EPL as a foundational subsystem.

Do not treat it as metadata.

Treat theoretical reasoning as first-class data.
