import copy
import hashlib

from pydantic import BaseModel, Field

from .models import (
    Actor,
    ActorKind,
    AuditEvent,
    EpistemicLink,
    EpistemicState,
    EvidenceBundle,
    ProvenanceRecord,
)
from .refs import ArtifactReference
from .validation import EplValidator


class MigrationPreview(BaseModel):
    artifact_count: int
    link_count: int
    artifacts: list[dict] = Field(default_factory=list)
    links: list[dict] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class MigrationResult(BaseModel):
    artifact_count: int
    link_count: int
    warnings: list[str] = Field(default_factory=list)


def _stable_id(prefix: str, namespace: str, kind: str, identifier: str) -> str:
    digest = hashlib.sha256(f"{namespace}:{kind}:{identifier}".encode()).hexdigest()[:8]
    return f"{prefix}-{digest.upper()}"


def redact_sensitive_parameters(parameters: dict) -> dict:
    sensitive = {
        "password",
        "secret",
        "token",
        "api_key",
        "authorization",
        "credential",
    }
    redacted = {}
    for key, value in parameters.items():
        if any(token in key.lower() for token in sensitive):
            redacted[key] = "[REDACTED]"
        elif isinstance(value, dict):
            redacted[key] = redact_sensitive_parameters(value)
        else:
            redacted[key] = value
    return redacted


class LegacyMigrator:
    """Copy existing corpus content into EPL evidence bundles without rewriting legacy state."""

    def __init__(self, corpus):
        self.corpus = corpus

    def _actor(self) -> Actor:
        return Actor(id="migration", kind=ActorKind.TOOL, name="LegacyMigrator")

    def _provenance(self, reference: ArtifactReference) -> ProvenanceRecord:
        return ProvenanceRecord(
            created_by=self._actor(),
            source_artifacts=[reference],
            extraction_method="legacy-corpus-adapter",
            transformation_operations=[],
        )

    def _document_bundles(self) -> list[EvidenceBundle]:
        bundles = []
        for document in self.corpus.documents:
            reference = ArtifactReference(
                namespace="corpus",
                kind="document",
                identifier=str(document.id),
                locator=f"documents[{document.id}]",
            )
            bundles.append(
                EvidenceBundle(
                    id=_stable_id("EV", "corpus", "document", str(document.id)),
                    title=f"Document {document.id}",
                    summary="Migrated document evidence",
                    responsible_party="migration",
                    provenance=self._provenance(reference),
                    references=[reference],
                    inclusion_rationale="Created by the opt-in document migration adapter",
                )
            )
        return bundles

    def _metadata_bundles(self) -> list[EvidenceBundle]:
        bundles = []
        for key in sorted(self.corpus.metadata, key=str):
            if key in {"graph", "relationships"}:
                continue
            reference = ArtifactReference(
                namespace="corpus",
                kind="metadata",
                identifier=str(key),
                locator=f"metadata.{key}",
            )
            bundles.append(
                EvidenceBundle(
                    id=_stable_id("EV", "corpus", "metadata", str(key)),
                    title=f"Metadata {key}",
                    summary="Migrated corpus metadata evidence",
                    responsible_party="migration",
                    provenance=self._provenance(reference),
                    references=[reference],
                    inclusion_rationale="Created by the opt-in metadata migration adapter",
                )
            )
        return bundles

    def _relationship_bundles(self) -> list[EvidenceBundle]:
        bundles = []
        relationships = self.corpus.metadata.get("relationships", [])
        if not isinstance(relationships, list):
            return bundles
        for index, relationship in enumerate(relationships):
            if not isinstance(relationship, dict):
                continue
            first = relationship.get("first")
            second = relationship.get("second")
            relation = relationship.get("relation")
            if not all(
                isinstance(value, str) and value for value in (first, second, relation)
            ):
                continue
            identifier = f"{index}:{first}:{second}:{relation}"
            references = [
                ArtifactReference(
                    namespace="corpus", kind="relationship", identifier=first
                ),
                ArtifactReference(
                    namespace="corpus", kind="relationship", identifier=second
                ),
            ]
            bundles.append(
                EvidenceBundle(
                    id=_stable_id("EV", "corpus", "relationship", identifier),
                    title=f"Legacy relationship {index + 1}",
                    summary=f"Migrated legacy relationship: {relation}",
                    responsible_party="migration",
                    provenance=ProvenanceRecord(
                        created_by=self._actor(),
                        source_artifacts=references,
                        extraction_method="legacy-relationship-adapter",
                    ),
                    references=references,
                    inclusion_rationale="Copied from corpus.metadata.relationships; the source was preserved",
                )
            )
        return bundles

    def _build_state(self) -> tuple[EpistemicState, list[EpistemicLink]]:
        state = EpistemicState.model_validate(
            copy.deepcopy(self.corpus.epl.model_dump(mode="json"))
        )
        existing_ids = {artifact.id for artifact in state.artifacts}
        artifacts = (
            self._document_bundles()
            + self._metadata_bundles()
            + self._relationship_bundles()
        )
        for artifact in artifacts:
            if artifact.id not in existing_ids:
                state.artifacts.append(artifact)
                existing_ids.add(artifact.id)
        return state, state.links

    def preview(self) -> MigrationPreview:
        state, links = self._build_state()
        existing_count = len(self.corpus.epl.artifacts)
        existing_ids = {artifact.id for artifact in self.corpus.epl.artifacts}
        new_artifacts = [
            artifact.model_dump(mode="json")
            for artifact in state.artifacts
            if artifact.id not in existing_ids
        ]
        warnings = []
        if not new_artifacts:
            warnings.append("No new EPL evidence bundles would be created")
        normalized_artifacts = []
        for artifact in new_artifacts:
            normalized = copy.deepcopy(artifact)
            normalized.pop("created_at", None)
            normalized.pop("updated_at", None)
            if "provenance" in normalized:
                normalized["provenance"].pop("created_at", None)
            normalized_artifacts.append(normalized)
        return MigrationPreview(
            artifact_count=(
                len(normalized_artifacts)
                if existing_count == len(self.corpus.epl.artifacts)
                else len(state.artifacts)
            ),
            link_count=len(links),
            artifacts=normalized_artifacts,
            links=[link.model_dump(mode="json") for link in links],
            warnings=warnings,
        )

    def apply(self, validate: bool = True) -> MigrationResult:
        relationships = self.corpus.metadata.get("relationships", [])
        if isinstance(relationships, list):
            for relationship in relationships:
                if not isinstance(relationship, dict) or not all(
                    isinstance(value, str) and value
                    for value in (
                        relationship.get("first"),
                        relationship.get("second"),
                        relationship.get("relation"),
                    )
                ):
                    raise ValueError(  # noqa: TRY003
                        "Migration validation failed: invalid legacy relationship"
                    )

        original_state = copy.deepcopy(self.corpus.epl)
        preview = self.preview()
        try:
            state, _ = self._build_state()
            if preview.artifact_count:
                self.corpus.epl = state
                existing_ids = {artifact.id for artifact in original_state.artifacts}
                for artifact in state.artifacts:
                    if artifact.id not in existing_ids:
                        sequence = len(self.corpus.epl.audit_events) + 1
                        self.corpus.epl.audit_events.append(
                            AuditEvent(
                                id=f"EVT-{sequence:04d}",
                                sequence_number=sequence,
                                actor=self._actor(),
                                action="migrate",
                                target_artifact=artifact.id,
                                target_version=artifact.version,
                            )
                        )
                self.corpus.epl.revision += 1
                if validate:
                    report = EplValidator(self.corpus).validate()
                    if not report.is_valid:
                        raise ValueError(  # noqa: TRY301
                            "Migration validation failed: "
                            + "; ".join(issue.message for issue in report.errors)
                        )
            return MigrationResult(
                artifact_count=preview.artifact_count,
                link_count=preview.link_count,
                warnings=preview.warnings,
            )
        except Exception:
            self.corpus.epl = original_state
            raise
