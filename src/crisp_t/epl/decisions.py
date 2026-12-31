from datetime import UTC, datetime

from .models import (
    Actor,
    ActorKind,
    ArtifactStatus,
    AuditEvent,
    BaseArtifact,
    Decision,
    LinkType,
    ProvenanceRecord,
)


class DecisionService:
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
        self, actor: Actor, action: str, target: BaseArtifact, result: str
    ) -> None:
        sequence = len(self.corpus.epl.audit_events) + 1
        self.corpus.epl.audit_events.append(
            AuditEvent(
                id=f"EVT-{sequence:04d}",
                sequence_number=sequence,
                actor=actor,
                action=action,
                target_artifact=target.id,
                target_version=target.version,
                result=result,
            )
        )

    def _decision(
        self,
        target: BaseArtifact,
        requested_action: str,
        decision: str,
        rationale: str,
        actor: Actor,
        alternatives_considered: list[str],
        target_version: int | None,
    ) -> Decision:
        if actor.kind != ActorKind.HUMAN:
            raise PermissionError(  # noqa: TRY003
                "Only a human actor may approve or reject protected transitions"
            )
        number = 1
        while any(item.id == f"DEC-{number:03d}" for item in self.corpus.epl.artifacts):
            number += 1
        record = Decision(
            id=f"DEC-{number:03d}",
            title=f"Decision for {target.id}",
            summary=rationale,
            responsible_party=actor.id,
            provenance=ProvenanceRecord(created_by=actor),
            target=target.id,
            target_version=target_version,
            requested_action=requested_action,
            decision=decision,
            rationale=rationale,
            alternatives_considered=alternatives_considered,
        )
        self.corpus.epl.artifacts.append(record)
        self.corpus.epl.revision += 1
        return record

    def approve(
        self,
        artifact_id: str,
        *,
        requested_action: str,
        rationale: str,
        actor: Actor,
        target_version: int | None = None,
        alternatives_considered: list[str] | None = None,
    ) -> BaseArtifact:
        target = self._artifact(artifact_id)
        if actor.kind != ActorKind.HUMAN:
            raise PermissionError(  # noqa: TRY003
                "AI and tool actors cannot approve protected transitions"
            )

        if target_version is not None and target_version != target.version:
            raise ValueError(  # noqa: TRY003
                f"Decision target version is stale: expected {target.version}, received {target_version}"
            )

        if requested_action in {
            "validate",
            "validated",
            "activate",
            "active",
            "approve_theory_path",
        }:
            supporting_links = [
                link
                for link in self.corpus.epl.links
                if link.type == LinkType.SUPPORTS
                and (link.target == artifact_id or link.source == artifact_id)
            ]
            supporting_ids = getattr(target, "supported_by", [])
            if not supporting_links and not supporting_ids:
                raise ValueError(
                    "Protected activation requires supporting evidence"
                )  # noqa: TRY003

            if target.confidence and target.confidence.label == "high":
                has_alternative = any(
                    link.type == LinkType.CONSIDERS
                    and (
                        (link.target == artifact_id and link.source.startswith("ALT-"))
                        or (
                            link.source == artifact_id
                            and link.target.startswith("ALT-")
                        )
                    )
                    for link in self.corpus.epl.links
                )
                if not has_alternative and not alternatives_considered:
                    raise ValueError(  # noqa: TRY003
                        "High-confidence activation requires an alternative or approved rationale"
                    )

        self._decision(
            target,
            requested_action,
            "approve",
            rationale,
            actor,
            alternatives_considered or [],
            target.version,
        )
        if requested_action in {"validate", "validated"}:
            status = ArtifactStatus.VALIDATED
        elif (
            requested_action in {"activate", "active"}
            or requested_action == "approve_theory_path"
        ):
            status = ArtifactStatus.ACTIVE
        else:
            status = ArtifactStatus.VALIDATED

        updated = target.model_copy(deep=True)
        updated.status = status
        updated.responsible_party = actor.id
        updated.version += 1
        updated.updated_at = datetime.now(UTC)
        self._replace(updated)
        self.corpus.epl.revision += 1
        self._audit(actor, "approve", updated, "accepted")
        return updated

    def reject(
        self,
        artifact_id: str,
        *,
        requested_action: str,
        rationale: str,
        actor: Actor,
        target_version: int | None = None,
        alternatives_considered: list[str] | None = None,
    ) -> BaseArtifact:
        target = self._artifact(artifact_id)
        if actor.kind != ActorKind.HUMAN:
            raise PermissionError(  # noqa: TRY003
                "AI and tool actors cannot reject protected transitions"
            )
        if target_version is not None and target_version != target.version:
            raise ValueError("Decision target version is stale")  # noqa: TRY003
        self._decision(
            target,
            requested_action,
            "reject",
            rationale,
            actor,
            alternatives_considered or [],
            target.version,
        )
        updated = target.model_copy(deep=True)
        updated.status = ArtifactStatus.REJECTED
        updated.version += 1
        updated.updated_at = datetime.now(UTC)
        self._replace(updated)
        self.corpus.epl.revision += 1
        self._audit(actor, "reject", updated, "accepted")
        return updated

    def has_approval(self, artifact_id: str, target_version: int | None = None) -> bool:
        for artifact in self.corpus.epl.artifacts:
            if (
                isinstance(artifact, Decision)
                and artifact.target == artifact_id
                and artifact.decision == "approve"
                and (
                    target_version is None or artifact.target_version == target_version
                )
            ):
                return True
        return False
