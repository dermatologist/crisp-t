from datetime import UTC, datetime
from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator

from .refs import ArtifactReference


def utc_now() -> datetime:
    return datetime.now(UTC)


class ArtifactStatus(str, Enum):
    PROPOSED = "proposed"
    UNDER_REVIEW = "under_review"
    VALIDATED = "validated"
    ACTIVE = "active"
    REJECTED = "rejected"
    DEPRECATED = "deprecated"


class LinkStatus(str, Enum):
    PROPOSED = "proposed"
    APPROVED = "approved"
    REJECTED = "rejected"
    DEPRECATED = "deprecated"


class LinkType(str, Enum):
    SUPPORTS = "SUPPORTS"
    CONTRADICTS = "CONTRADICTS"
    DERIVED_FROM = "DERIVED_FROM"
    DEPENDS_ON = "DEPENDS_ON"
    REFINES = "REFINES"
    CONSIDERS = "CONSIDERS"
    MATERIALIZES = "MATERIALIZES"


class ActorKind(str, Enum):
    HUMAN = "human"
    AI = "ai"
    TOOL = "tool"
    SYSTEM = "system"


class Actor(BaseModel):
    id: str
    kind: ActorKind
    name: str | None = None
    model: str | None = None
    version: str | None = None


class TransformationOperation(BaseModel):
    operation_type: str
    tool_or_method: str
    version: str | None = None
    source_references: list[ArtifactReference] = Field(default_factory=list)
    output_reference: ArtifactReference | None = None
    actor: Actor
    timestamp: datetime = Field(default_factory=utc_now)
    parameters: dict = Field(default_factory=dict)


class ProvenanceRecord(BaseModel):
    created_by: Actor
    contributors: list[Actor] = Field(default_factory=list)
    source_artifacts: list[ArtifactReference] = Field(default_factory=list)
    extraction_method: str | None = None
    transformation_operations: list[TransformationOperation] = Field(
        default_factory=list
    )
    created_at: datetime = Field(default_factory=utc_now)


class EvidenceQuality(BaseModel):
    sample_size: int | None = None
    methodology_rigor: Literal["unknown", "low", "moderate", "high"] = "unknown"
    source_reliability: Literal["unknown", "low", "moderate", "high"] = "unknown"
    data_collection_quality: Literal["unknown", "low", "moderate", "high"] = "unknown"
    directness: Literal["unknown", "indirect", "supporting", "direct"] = "unknown"
    bias_notes: list[str] = Field(default_factory=list)
    reviewed_by: str | None = None


class ConfidenceAssessment(BaseModel):
    label: Literal["low", "moderate", "high"]
    score: float | None = Field(default=None, ge=0, le=1)
    method: Literal["human", "heuristic_v1", "imported"]
    rationale: str
    evidence_snapshot: str
    contradiction_snapshot: str
    assessed_by: Actor
    assessed_at: datetime = Field(default_factory=utc_now)
    override: bool = False


class BaseArtifact(BaseModel):
    id: str
    type: str
    title: str
    summary: str
    status: ArtifactStatus = ArtifactStatus.PROPOSED
    responsible_party: str
    provenance: ProvenanceRecord
    confidence: ConfidenceAssessment | None = None
    confidence_history: list[ConfidenceAssessment] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    version: int = Field(default=1, ge=1)


class Assumption(BaseArtifact):
    type: Literal["assumption"] = "assumption"
    statement: str
    rationale: str | None = None
    validation_criteria: list[str] = Field(default_factory=list)
    dependent_artifact_ids: list[str] = Field(default_factory=list)


class Construct(BaseArtifact):
    type: Literal["construct"] = "construct"
    definition: str
    indicators: list[str] = Field(default_factory=list)
    related_constructs: list[str] = Field(default_factory=list)


class EvidenceBundle(BaseArtifact):
    type: Literal["evidence_bundle"] = "evidence_bundle"
    references: list[ArtifactReference] = Field(default_factory=list)
    inclusion_rationale: str
    exclusion_rationale: str | None = None
    quality_assessments: list[EvidenceQuality] = Field(default_factory=list)


class Proposition(BaseArtifact):
    type: Literal["proposition"] = "proposition"
    statement: str
    scope: str | None = None
    conditions: list[str] = Field(default_factory=list)


class Inference(BaseArtifact):
    type: Literal["inference"] = "inference"
    statement: str
    supported_by: list[str] = Field(default_factory=list)
    challenged_by: list[str] = Field(default_factory=list)
    alternatives: list[str] = Field(default_factory=list)


class AlternativeExplanation(BaseArtifact):
    type: Literal["alternative"] = "alternative"
    statement: str
    evidence: list[ArtifactReference] = Field(default_factory=list)
    testing_strategy: str | None = None


class JointDisplayEvidenceStream(BaseModel):
    type: str
    selector: str
    stream_id: str | None = None
    label: str | None = None
    role: Literal["qualitative", "numeric", "context", "artifact"] | None = None
    unit: str | None = None
    datatype: str | None = None
    join_key: str | None = None
    aggregation: str | None = None
    description: str | None = None

    @model_validator(mode="after")
    def build_stream_id(self):
        if not self.stream_id:
            digest = f"{self.type}:{self.selector}"
            self.stream_id = digest.replace(" ", "_")
        if not self.label:
            self.label = self.selector.replace("_", " ").title()
        return self


class JointDisplayStreamResult(BaseModel):
    stream_id: str
    label: str
    type: str
    selector: str
    status: Literal["resolved", "unresolved", "partial", "unsupported", "stale"]
    value: object | None = None
    records: list[dict] = Field(default_factory=list)
    summary: dict = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    unresolved_reason: str | None = None


class JointDisplayMaterialization(BaseModel):
    display_id: str
    status: Literal["complete", "partial", "unresolved", "stale"]
    materialized_at: datetime = Field(default_factory=utc_now)
    stream_count: int
    resolved_count: int
    unresolved_count: int
    streams: list[JointDisplayStreamResult] = Field(default_factory=list)
    human_summary: dict = Field(default_factory=dict)
    integration_status: str = "unresolved"
    unresolved: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class JointDisplay(BaseArtifact):
    type: Literal["joint_display"] = "joint_display"
    question: str
    evidence_streams: list[JointDisplayEvidenceStream] = Field(default_factory=list)
    comparison_dimensions: list[str] = Field(default_factory=list)
    desired_output_fields: list[str] = Field(default_factory=list)
    meta_inference: str | None = None
    integration_status: Literal[
        "convergence",
        "complementarity",
        "expansion",
        "explanation",
        "development",
        "sampling",
        "contradiction",
        "unresolved",
    ] = "unresolved"
    unit_of_analysis: str | None = None
    linkage: dict = Field(default_factory=dict)
    materialization_result: JointDisplayMaterialization | dict | None = None


class TheoryPath(BaseArtifact):
    type: Literal["theory_path"] = "theory_path"
    artifact_ids: list[str] = Field(default_factory=list)
    edge_ids: list[str] = Field(default_factory=list)
    scope: str | None = None


class AgentAction(BaseArtifact):
    type: Literal["agent_action"] = "agent_action"
    actor: Actor
    action_type: str
    inputs: dict = Field(default_factory=dict)
    outputs: dict = Field(default_factory=dict)
    policy_result: str | None = None


class Decision(BaseArtifact):
    type: Literal["decision"] = "decision"
    target: str
    target_version: int | None = None
    requested_action: str
    decision: Literal["approve", "reject"]
    rationale: str
    alternatives_considered: list[str] = Field(default_factory=list)


EpistemicArtifact = Annotated[
    Assumption
    | Construct
    | EvidenceBundle
    | Proposition
    | Inference
    | AlternativeExplanation
    | JointDisplay
    | TheoryPath
    | AgentAction
    | Decision,
    Field(discriminator="type"),
]


class EpistemicLink(BaseModel):
    id: str
    source: str
    target: str
    type: LinkType
    status: LinkStatus = LinkStatus.PROPOSED
    provenance: ProvenanceRecord


class AuditEvent(BaseModel):
    id: str
    timestamp: datetime = Field(default_factory=utc_now)
    sequence_number: int
    actor: Actor
    action: str
    target_artifact: str
    target_version: int
    result: Literal["accepted", "rejected", "blocked", "warning"] = "accepted"
    linked_evidence_snapshot: str | None = None
    confidence_before: float | None = None
    confidence_after: float | None = None


class EpistemicPolicy(BaseModel):
    confidence_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "support": 0.30,
            "diversity": 0.20,
            "methods": 0.15,
            "quality": 0.15,
            "directness": 0.10,
            "contradiction": 0.30,
            "missingness": 0.10,
        }
    )
    confidence_thresholds: dict[str, float] = Field(
        default_factory=lambda: {"low": 0.40, "moderate": 0.70}
    )
    confidence_change_without_evidence: float = 0.10
    repeated_approval_cycles: int = 3
    repeated_rejected_proposal_cycles: int = 2
    minimum_methods_for_high_confidence: int = 2
    minimum_alternatives_for_high_confidence: int = 1


class EpistemicState(BaseModel):
    schema_version: str = "3.1"
    revision: int = 0
    artifacts: list[EpistemicArtifact] = Field(default_factory=list)
    links: list[EpistemicLink] = Field(default_factory=list)
    audit_events: list[AuditEvent] = Field(default_factory=list)
    policy: EpistemicPolicy = Field(default_factory=EpistemicPolicy)

    @model_validator(mode="after")
    def validate_unique_artifact_ids(self):
        ids = [artifact.id for artifact in self.artifacts]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate EPL artifact ID")  # noqa: TRY003
        link_ids = [link.id for link in self.links]
        if len(link_ids) != len(set(link_ids)):
            raise ValueError("Duplicate EPL link ID")  # noqa: TRY003
        return self
