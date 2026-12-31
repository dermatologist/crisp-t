import hashlib
import json
from datetime import UTC, datetime
from typing import ClassVar

from pydantic import BaseModel, Field

from .models import (
    Actor,
    AuditEvent,
    BaseArtifact,
    ConfidenceAssessment,
    EvidenceBundle,
    Inference,
    LinkType,
)


class ConfidenceResult(BaseModel):
    artifact_id: str
    label: str
    score: float
    evidence_snapshot: str
    contradiction_snapshot: str
    warnings: list[str] = Field(default_factory=list)


class ConfidenceService:
    QUALITY: ClassVar[dict[str, float]] = {
        "unknown": 0.0,
        "low": 0.25,
        "moderate": 0.60,
        "high": 1.0,
    }
    DIRECTNESS: ClassVar[dict[str, float]] = {
        "unknown": 0.0,
        "indirect": 0.25,
        "supporting": 0.60,
        "direct": 1.0,
    }

    def __init__(self, corpus):
        self.corpus = corpus

    def _artifact(self, artifact_id: str) -> BaseArtifact:
        for artifact in self.corpus.epl.artifacts:
            if artifact.id == artifact_id:
                return artifact
        raise ValueError(f"Unknown EPL artifact: {artifact_id}")  # noqa: TRY003

    def _replace(self, updated: BaseArtifact) -> None:
        for index, artifact in enumerate(self.corpus.epl.artifacts):
            if artifact.id == updated.id:
                self.corpus.epl.artifacts[index] = updated
                return

    def _audit(
        self,
        action: str,
        artifact: BaseArtifact,
        before: float | None,
        after: float | None,
    ) -> None:
        sequence = len(self.corpus.epl.audit_events) + 1
        self.corpus.epl.audit_events.append(
            AuditEvent(
                id=f"EVT-{sequence:04d}",
                sequence_number=sequence,
                actor=Actor(id="confidence-service", kind="tool"),
                action=action,
                target_artifact=artifact.id,
                target_version=artifact.version,
                confidence_before=before,
                confidence_after=after,
            )
        )

    def evidence_snapshot(self, artifact_id: str) -> str:
        supporting = set()
        contradictions = set()
        artifact = self._artifact(artifact_id)
        if isinstance(artifact, Inference):
            supporting.update(artifact.supported_by)
        for link in self.corpus.epl.links:
            if link.target != artifact_id:
                continue
            if link.type == LinkType.SUPPORTS:
                supporting.add(link.source)
            elif link.type == LinkType.CONTRADICTS:
                contradictions.add(link.source)
        payload = {
            "supporting": sorted(supporting),
            "contradictions": sorted(contradictions),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode()).hexdigest()

    def _quality_components(self, artifact: BaseArtifact):
        evidence: list[EvidenceBundle] = []
        if isinstance(artifact, Inference):
            evidence_ids = set(artifact.supported_by)
            for link in self.corpus.epl.links:
                if link.target == artifact.id and link.type == LinkType.SUPPORTS:
                    evidence_ids.add(link.source)
            evidence = [
                item
                for item in self.corpus.epl.artifacts
                if item.id in evidence_ids and isinstance(item, EvidenceBundle)
            ]

        quality_values = []
        directness_values = []
        source_types = set()
        method_types = set()
        total_references = 0
        references_without_quality = 0
        for bundle in evidence:
            total_references += len(bundle.references)
            source_types.update(reference.kind for reference in bundle.references)
            if bundle.provenance.extraction_method:
                method_types.add(bundle.provenance.extraction_method)
            if bundle.quality_assessments:
                for quality in bundle.quality_assessments:
                    quality_values.extend(
                        [
                            self.QUALITY[quality.methodology_rigor],
                            self.QUALITY[quality.source_reliability],
                            self.QUALITY[quality.data_collection_quality],
                        ]
                    )
                    directness_values.append(self.DIRECTNESS[quality.directness])
                references_without_quality += max(
                    0, len(bundle.references) - len(bundle.quality_assessments)
                )
            else:
                references_without_quality += len(bundle.references)

        mean_quality = (
            sum(quality_values) / len(quality_values) if quality_values else 0.0
        )
        mean_directness = (
            sum(directness_values) / len(directness_values)
            if directness_values
            else 0.0
        )
        missingness = (
            references_without_quality / total_references if total_references else 1.0
        )
        return (
            evidence,
            source_types,
            method_types,
            mean_quality,
            mean_directness,
            missingness,
        )

    def assess(self, artifact_id: str) -> ConfidenceResult:
        artifact = self._artifact(artifact_id)
        evidence, source_types, method_types, quality, directness, missingness = (
            self._quality_components(artifact)
        )
        supporting_count = len(evidence)
        contradiction_count = sum(
            1
            for link in self.corpus.epl.links
            if link.target == artifact_id and link.type == LinkType.CONTRADICTS
        )

        policy = self.corpus.epl.policy
        raw = (
            policy.confidence_weights.get("support", 0.30)
            * min(supporting_count / 3, 1.0)
            + policy.confidence_weights.get("diversity", 0.20)
            * min(len(source_types) / 2, 1.0)
            + policy.confidence_weights.get("methods", 0.15)
            * min(len(method_types) / 2, 1.0)
            + policy.confidence_weights.get("quality", 0.15) * quality
            + policy.confidence_weights.get("directness", 0.10) * directness
            - policy.confidence_weights.get("contradiction", 0.30)
            * contradiction_count
            / (supporting_count + 1)
            - policy.confidence_weights.get("missingness", 0.10) * missingness
        )
        score = max(0.0, min(1.0, raw))

        warnings = []
        if quality == 0.0:
            warnings.append("insufficient_assessment: quality coverage is unknown")
        if directness == 0.0:
            warnings.append("insufficient_assessment: directness coverage is unknown")

        thresholds = policy.confidence_thresholds
        if score < thresholds.get("low", 0.40):
            label = "low"
        elif score < thresholds.get("moderate", 0.70):
            label = "moderate"
        else:
            label = "high" if quality > 0.0 and directness > 0.0 else "moderate"

        if label == "high":
            has_alternative = any(
                link.target == artifact_id
                and link.type == LinkType.CONSIDERS
                and any(
                    item.id == link.source and item.type == "alternative"
                    for item in self.corpus.epl.artifacts
                )
                for link in self.corpus.epl.links
            )
            if not has_alternative:
                label = "moderate"
                warnings.append("high_confidence_without_alternative")

        snapshot = self.evidence_snapshot(artifact_id)
        contradiction_snapshot = hashlib.sha256(
            str(
                sorted(
                    link.source
                    for link in self.corpus.epl.links
                    if link.target == artifact_id and link.type == LinkType.CONTRADICTS
                )
            ).encode()
        ).hexdigest()
        assessment = ConfidenceAssessment(
            label=label,
            score=score,
            method="heuristic_v1",
            rationale="Deterministic evidence-support heuristic",
            evidence_snapshot=snapshot,
            contradiction_snapshot=contradiction_snapshot,
            assessed_by=Actor(id="confidence-service", kind="tool"),
        )

        before = artifact.confidence.score if artifact.confidence else None
        updated = artifact.model_copy(deep=True)
        updated.confidence_history = [*artifact.confidence_history, assessment]
        updated.confidence = assessment
        updated.updated_at = datetime.now(UTC)
        updated.version += 1
        self._replace(updated)
        self.corpus.epl.revision += 1
        self._audit("assess_confidence", updated, before, score)
        return ConfidenceResult(
            artifact_id=artifact_id,
            label=label,
            score=score,
            evidence_snapshot=snapshot,
            contradiction_snapshot=contradiction_snapshot,
            warnings=warnings,
        )

    def set_manual(
        self,
        artifact_id: str,
        actor: Actor,
        rationale: str,
        *,
        label: str,
        score: float,
    ) -> ConfidenceAssessment:
        artifact = self._artifact(artifact_id)
        if actor.kind != "human":
            raise PermissionError(  # noqa: TRY003
                "Only a human actor may manually set confidence"
            )
        before = artifact.confidence.score if artifact.confidence else None
        assessment = ConfidenceAssessment(
            label=label,
            score=max(0.0, min(1.0, score)),
            method="human",
            rationale=rationale,
            evidence_snapshot=self.evidence_snapshot(artifact_id),
            contradiction_snapshot=hashlib.sha256(str([]).encode()).hexdigest(),
            assessed_by=actor,
            override=before is not None,
        )
        updated = artifact.model_copy(deep=True)
        updated.confidence_history = [*artifact.confidence_history, assessment]
        updated.confidence = assessment
        updated.version += 1
        updated.updated_at = datetime.now(UTC)
        self._replace(updated)
        self.corpus.epl.revision += 1
        self._audit("set_confidence", updated, before, assessment.score)
        return assessment
