from dataclasses import dataclass

from .models import (
    AlternativeExplanation,
    ArtifactStatus,
    Assumption,
    Decision,
    Inference,
    LinkType,
)


@dataclass(frozen=True)
class MonitorWarning:
    code: str
    message: str
    target: str | None = None
    blocking: bool = False


class FeedbackMonitor:
    def __init__(self, corpus):
        self.corpus = corpus

    def monitor(self) -> list[MonitorWarning]:
        warnings = []
        for artifact in self.corpus.epl.artifacts:
            if isinstance(artifact, Inference):
                warnings.extend(self._inference_warnings(artifact))
            if artifact.status == ArtifactStatus.ACTIVE:
                warnings.extend(self._assumption_drift(artifact))
        warnings.extend(self._confidence_change_warnings())
        return warnings

    def _inference_warnings(self, inference: Inference) -> list[MonitorWarning]:
        warnings = []
        if inference.confidence and inference.confidence.label == "high":
            has_alternative = any(
                link.target == inference.id
                and link.type == LinkType.CONSIDERS
                and any(
                    item.id == link.source and isinstance(item, AlternativeExplanation)
                    for item in self.corpus.epl.artifacts
                )
                for link in self.corpus.epl.links
            )
            has_decision = any(
                isinstance(item, Decision)
                and item.target == inference.id
                and item.decision == "approve"
                for item in self.corpus.epl.artifacts
            )
            if not has_alternative and not has_decision:
                warnings.append(
                    MonitorWarning(
                        "high-confidence-without-alternative",
                        "High confidence is reported without an alternative explanation or approved decision",
                        inference.id,
                        True,
                    )
                )
        return warnings

    def _assumption_drift(self, artifact) -> list[MonitorWarning]:
        if artifact.status != ArtifactStatus.ACTIVE or not isinstance(
            artifact, Assumption
        ):
            return []
        dependent_ids = getattr(artifact, "dependent_artifact_ids", [])
        warnings = []
        if dependent_ids:
            warnings.append(
                MonitorWarning(
                    "assumption-drift",
                    "Active assumption remains referenced by affected validated artifacts",
                    artifact.id,
                    False,
                )
            )
        return warnings

    def _confidence_change_warnings(self) -> list[MonitorWarning]:
        warnings = []
        threshold = self.corpus.epl.policy.confidence_change_without_evidence
        for artifact in self.corpus.epl.artifacts:
            history = artifact.confidence_history
            if len(history) < 2:
                continue
            previous = history[-2]
            current = history[-1]
            if (
                current.score is not None
                and previous.score is not None
                and current.score - previous.score > threshold
                and current.evidence_snapshot == previous.evidence_snapshot
            ):
                warnings.append(
                    MonitorWarning(
                        "confidence-evidence-divergence",
                        "Confidence rose without a change in the evidence snapshot",
                        artifact.id,
                        True,
                    )
                )
        return warnings
