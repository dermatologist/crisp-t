from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, ClassVar

from .models import (
    Actor,
    ActorKind,
    AgentAction,
    AlternativeExplanation,
    ArtifactStatus,
    Assumption,
    AuditEvent,
    BaseArtifact,
    Construct,
    Decision,
    EpistemicLink,
    EvidenceBundle,
    Inference,
    JointDisplay,
    LinkStatus,
    LinkType,
    Proposition,
    ProvenanceRecord,
    TheoryPath,
)

if TYPE_CHECKING:
    from ..model.corpus import Corpus


class EplRegistry:
    """Corpus-owned registry for EPL mutations and append-only audit events."""

    PREFIXES: ClassVar[dict[type[BaseArtifact], str]] = {
        Assumption: "ASSUMP",
        Construct: "CON",
        EvidenceBundle: "EV",
        Proposition: "PROP",
        Inference: "INF",
        AlternativeExplanation: "ALT",
        JointDisplay: "JD",
        TheoryPath: "PATH",
        AgentAction: "ACT",
        Decision: "DEC",
    }

    def __init__(self, corpus: "Corpus"):
        self.corpus = corpus
        self._artifact_index: dict[str, BaseArtifact] = {
            artifact.id: artifact for artifact in corpus.epl.artifacts
        }

    def _refresh_index(self) -> None:
        self._artifact_index = {
            artifact.id: artifact for artifact in self.corpus.epl.artifacts
        }

    def _next_id(self, prefix: str) -> str:
        number = 1
        while f"{prefix}-{number:03d}" in self._artifact_index:
            number += 1
        return f"{prefix}-{number:03d}"

    def _system_actor(self) -> Actor:
        return Actor(id="system", kind=ActorKind.SYSTEM)

    def _append_audit(
        self,
        actor: Actor,
        action: str,
        target_artifact: str,
        target_version: int,
    ) -> None:
        sequence = len(self.corpus.epl.audit_events) + 1
        event = AuditEvent(
            id=f"EVT-{sequence:04d}",
            sequence_number=sequence,
            actor=actor,
            action=action,
            target_artifact=target_artifact,
            target_version=target_version,
        )
        self.corpus.epl.audit_events.append(event)

    def create(
        self, artifact_type: type[BaseArtifact], title: str, summary: str, **fields: Any
    ) -> BaseArtifact:
        prefix = self.PREFIXES.get(artifact_type)
        if prefix is None:
            raise ValueError(  # noqa: TRY003
                f"Unsupported EPL artifact type: {artifact_type.__name__}"
            )

        provenance = fields.get("provenance")
        if provenance is None:
            actor = fields.get("responsible_party")
            provenance = ProvenanceRecord(
                created_by=Actor(
                    id=str(actor) if actor else "system",
                    kind=ActorKind.HUMAN if actor else ActorKind.SYSTEM,
                )
            )

        actor = provenance.created_by
        artifact_fields = dict(fields)
        artifact_fields.pop("provenance", None)
        artifact = artifact_type(
            id=self._next_id(prefix),
            title=title,
            summary=summary,
            provenance=provenance,
            **artifact_fields,
        )
        self.corpus.epl.artifacts.append(artifact)
        self._artifact_index[artifact.id] = artifact
        self.corpus.epl.revision += 1
        self._append_audit(actor, "create", artifact.id, artifact.version)
        return artifact

    def get(self, artifact_id: str) -> BaseArtifact | None:
        self._refresh_index()
        return self._artifact_index.get(artifact_id)

    def list(
        self, artifact_type: type[BaseArtifact] | None = None
    ) -> list[BaseArtifact]:
        if artifact_type is None:
            return list(self.corpus.epl.artifacts)
        return [
            item
            for item in self.corpus.epl.artifacts
            if isinstance(item, artifact_type)
        ]

    def supersede(self, artifact_id: str, summary: str, reason: str) -> BaseArtifact:
        artifact = self.get(artifact_id)
        if artifact is None:
            raise ValueError(f"Unknown EPL artifact: {artifact_id}")  # noqa: TRY003
        updated = artifact.model_copy(
            update={
                "summary": summary,
                "version": artifact.version + 1,
                "updated_at": datetime.now(UTC),
                "tags": [*artifact.tags, f"superseded_reason:{reason}"],
            },
            deep=True,
        )
        index = next(
            i
            for i, item in enumerate(self.corpus.epl.artifacts)
            if item.id == artifact_id
        )
        self.corpus.epl.artifacts[index] = updated
        self._artifact_index[artifact_id] = updated
        self.corpus.epl.revision += 1
        self._append_audit(
            updated.provenance.created_by, "supersede", updated.id, updated.version
        )
        return updated

    def deprecate(self, artifact_id: str, reason: str) -> BaseArtifact:
        artifact = self.get(artifact_id)
        if artifact is None:
            raise ValueError(f"Unknown EPL artifact: {artifact_id}")  # noqa: TRY003
        if artifact.status in {ArtifactStatus.VALIDATED, ArtifactStatus.ACTIVE}:
            approved = any(
                isinstance(item, Decision)
                and item.target == artifact_id
                and item.decision == "approve"
                for item in self.corpus.epl.artifacts
            )
            if not approved:
                raise PermissionError(  # noqa: TRY003
                    "Deprecating a validated or active artifact requires a human Decision"
                )
        updated = artifact.model_copy(
            update={
                "status": ArtifactStatus.DEPRECATED,
                "version": artifact.version + 1,
                "updated_at": datetime.now(UTC),
                "tags": [*artifact.tags, f"deprecation_reason:{reason}"],
            },
            deep=True,
        )
        index = next(
            i
            for i, item in enumerate(self.corpus.epl.artifacts)
            if item.id == artifact_id
        )
        self.corpus.epl.artifacts[index] = updated
        self._artifact_index[artifact_id] = updated
        self.corpus.epl.revision += 1
        self._append_audit(
            updated.provenance.created_by, "deprecate", updated.id, updated.version
        )
        return updated

    def link(
        self,
        source: str,
        target: str,
        link_type: LinkType,
        provenance: ProvenanceRecord | None = None,
        status: LinkStatus = LinkStatus.PROPOSED,
    ) -> EpistemicLink:
        self._refresh_index()
        if source == target:
            raise ValueError("A self-link is not allowed")  # noqa: TRY003
        if source not in self._artifact_index or target not in self._artifact_index:
            raise ValueError(  # noqa: TRY003
                f"Dangling EPL link: source={source}, target={target}"
            )
        if any(
            link.source == source and link.target == target and link.type == link_type
            for link in self.corpus.epl.links
        ):
            raise ValueError(  # noqa: TRY003
                f"Duplicate EPL link: {source} -> {target} ({link_type.value})"
            )

        if provenance is None:
            provenance = ProvenanceRecord(created_by=self._system_actor())
        number = len(self.corpus.epl.links) + 1
        link = EpistemicLink(
            id=f"LINK-{number:03d}",
            source=source,
            target=target,
            type=link_type,
            status=status,
            provenance=provenance,
        )
        self.corpus.epl.links.append(link)
        self.corpus.epl.revision += 1
        self._append_audit(
            provenance.created_by, "link", target, self._artifact_index[target].version
        )
        return link
