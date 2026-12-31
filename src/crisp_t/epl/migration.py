import copy
import hashlib
import json
from typing import Literal

from pydantic import BaseModel, Field

from .models import (
    Actor,
    ActorKind,
    AuditEvent,
    EpistemicLink,
    EpistemicState,
    EvidenceBundle,
    EvidenceQuality,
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
    scope: dict[str, bool | str | list[str] | list[int]] = Field(default_factory=dict)
    source_counts: dict[str, int] = Field(default_factory=dict)


class MigrationResult(BaseModel):
    artifact_count: int
    link_count: int
    warnings: list[str] = Field(default_factory=list)
    scope: dict[str, bool | str | list[str] | list[int]] = Field(default_factory=dict)
    source_counts: dict[str, int] = Field(default_factory=dict)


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
    """Copy selected legacy corpus content into EPL migration-candidate bundles."""

    def __init__(
        self,
        corpus,
        *,
        include_documents: bool = False,
        include_metadata: bool = False,
        include_relationships: bool = False,
        dataframe_scope: Literal["none", "columns", "rows"] = "none",
        dataframe_columns: list[str] | None = None,
        dataframe_rows: list[int] | None = None,
    ):
        self.corpus = corpus
        self.include_documents = include_documents
        self.include_metadata = include_metadata
        self.include_relationships = include_relationships
        self.dataframe_scope = dataframe_scope
        self.dataframe_columns = dataframe_columns
        self.dataframe_rows = dataframe_rows

    def _scope(self) -> dict:
        return {
            "include_documents": self.include_documents,
            "include_metadata": self.include_metadata,
            "include_relationships": self.include_relationships,
            "dataframe_scope": self.dataframe_scope,
            "dataframe_columns": list(self.dataframe_columns or []),
            "dataframe_rows": list(self.dataframe_rows or []),
        }

    @staticmethod
    def _sha256(value) -> str:
        payload = json.dumps(value, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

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
        if not self.include_documents:
            return []
        bundles = []
        for document in self.corpus.documents:
            reference = ArtifactReference(
                namespace="corpus",
                kind="document",
                identifier=str(document.id),
                locator=f"documents[{document.id}]",
                sha256=self._sha256(document.model_dump(mode="json")),
            )
            bundles.append(
                EvidenceBundle(
                    id=_stable_id("EV", "corpus", "document", str(document.id)),
                    title=f"Document {document.id}",
                    summary="Migrated legacy source candidate; human review required",
                    responsible_party="migration",
                    provenance=self._provenance(reference),
                    references=[reference],
                    inclusion_rationale="Copied as a migration candidate; it is not an interpreted finding",
                    exclusion_rationale="Interpretive claims require a separate human or AI-proposed evidence bundle",
                    quality_assessments=[
                        EvidenceQuality(
                            bias_notes=[
                                "Legacy migration candidate; quality not yet assessed"
                            ]
                        )
                    ],
                    tags=["legacy-migration", "migration-candidate"],
                )
            )
        return bundles

    def _metadata_bundles(self) -> list[EvidenceBundle]:
        if not self.include_metadata:
            return []
        bundles = []
        for key in sorted(self.corpus.metadata, key=str):
            if key in {"graph", "relationships"}:
                continue
            value = self.corpus.metadata[key]
            reference = ArtifactReference(
                namespace="corpus",
                kind="metadata",
                identifier=str(key),
                locator=f"metadata.{key}",
                sha256=self._sha256(value),
            )
            bundles.append(
                EvidenceBundle(
                    id=_stable_id("EV", "corpus", "metadata", str(key)),
                    title=f"Metadata {key}",
                    summary="Migrated corpus metadata candidate; human review required",
                    responsible_party="migration",
                    provenance=self._provenance(reference),
                    references=[reference],
                    inclusion_rationale="Copied as a migration candidate; it is not an interpreted finding",
                    exclusion_rationale="Interpretive claims require a separate evidence bundle",
                    quality_assessments=[
                        EvidenceQuality(
                            bias_notes=[
                                "Legacy migration candidate; quality not yet assessed"
                            ]
                        )
                    ],
                    tags=["legacy-migration", "migration-candidate", "metadata"],
                )
            )
        return bundles

    def _relationship_bundles(self) -> list[EvidenceBundle]:
        if not self.include_relationships:
            return []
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
                    summary=f"Migrated legacy relationship candidate: {relation}",
                    responsible_party="migration",
                    provenance=ProvenanceRecord(
                        created_by=self._actor(),
                        source_artifacts=references,
                        extraction_method="legacy-relationship-adapter",
                    ),
                    references=references,
                    inclusion_rationale="Copied from corpus.metadata.relationships; the source was preserved",
                    exclusion_rationale="The relationship is migration context, not an interpreted finding",
                    quality_assessments=[
                        EvidenceQuality(
                            bias_notes=[
                                "Legacy migration candidate; quality not yet assessed"
                            ]
                        )
                    ],
                    tags=["legacy-migration", "migration-candidate", "relationship"],
                )
            )
        return bundles

    def _dataframe_bundles(self) -> list[EvidenceBundle]:
        if self.dataframe_scope == "none" or self.corpus.df is None:
            return []

        bundles = []
        if self.dataframe_scope == "columns":
            columns = self.dataframe_columns or list(self.corpus.df.columns)
            for column in columns:
                if column not in self.corpus.df.columns:
                    continue
                value = self.corpus.df[column].to_dict()
                reference = ArtifactReference(
                    namespace="corpus",
                    kind="dataframe-column",
                    identifier=str(column),
                    sha256=self._sha256(value),
                )
                bundles.append(
                    EvidenceBundle(
                        id=_stable_id("EV", "corpus", "dataframe-column", str(column)),
                        title=f"DataFrame column {column}",
                        summary="Migrated legacy DataFrame column candidate; human review required",
                        responsible_party="migration",
                        provenance=ProvenanceRecord(
                            created_by=self._actor(),
                            source_artifacts=[reference],
                            extraction_method="legacy-dataframe-column-adapter",
                        ),
                        references=[reference],
                        inclusion_rationale="Copied as an explicitly selected migration candidate",
                        exclusion_rationale="Column values are source material, not an interpreted finding",
                        quality_assessments=[
                            EvidenceQuality(
                                sample_size=len(self.corpus.df),
                                bias_notes=[
                                    "Legacy migration candidate; quality not yet assessed"
                                ],
                            )
                        ],
                        tags=[
                            "legacy-migration",
                            "migration-candidate",
                            "dataframe-column",
                        ],
                    )
                )

        if self.dataframe_scope == "rows":
            for row_index in self.dataframe_rows or []:
                try:
                    value = self.corpus.df.iloc[row_index].to_dict()
                except (IndexError, ValueError, TypeError):
                    continue
                identifier = str(row_index)
                reference = ArtifactReference(
                    namespace="corpus",
                    kind="dataframe-row",
                    identifier=identifier,
                    sha256=self._sha256(value),
                )
                bundles.append(
                    EvidenceBundle(
                        id=_stable_id("EV", "corpus", "dataframe-row", identifier),
                        title=f"DataFrame row {row_index}",
                        summary="Migrated selected legacy DataFrame row candidate; human review required",
                        responsible_party="migration",
                        provenance=ProvenanceRecord(
                            created_by=self._actor(),
                            source_artifacts=[reference],
                            extraction_method="legacy-dataframe-row-adapter",
                        ),
                        references=[reference],
                        inclusion_rationale="Copied only because this row was explicitly selected",
                        exclusion_rationale="Row values are source material, not an interpreted finding",
                        quality_assessments=[
                            EvidenceQuality(
                                sample_size=1,
                                bias_notes=[
                                    "Legacy migration candidate; quality not yet assessed"
                                ],
                            )
                        ],
                        tags=[
                            "legacy-migration",
                            "migration-candidate",
                            "dataframe-row",
                        ],
                    )
                )
        return bundles

    def _source_counts(self) -> dict[str, int]:
        relationship_count = 0
        relationships = self.corpus.metadata.get("relationships", [])
        if isinstance(relationships, list):
            relationship_count = sum(
                1
                for relationship in relationships
                if isinstance(relationship, dict)
                and all(
                    isinstance(relationship.get(key), str) and relationship.get(key)
                    for key in ("first", "second", "relation")
                )
            )

        dataframe_columns = 0
        dataframe_rows = 0
        if self.corpus.df is not None:
            if self.dataframe_scope == "columns":
                columns = self.dataframe_columns or list(self.corpus.df.columns)
                dataframe_columns = sum(
                    column in self.corpus.df.columns for column in columns
                )
            elif self.dataframe_scope == "rows":
                dataframe_rows = sum(
                    0 <= row_index < len(self.corpus.df)
                    for row_index in (self.dataframe_rows or [])
                )

        return {
            "documents": len(self.corpus.documents) if self.include_documents else 0,
            "metadata": sum(
                1
                for key in self.corpus.metadata
                if self.include_metadata and key not in {"graph", "relationships"}
            ),
            "relationships": relationship_count if self.include_relationships else 0,
            "dataframe_columns": dataframe_columns,
            "dataframe_rows": dataframe_rows,
            "dataframe_rows_available": (
                len(self.corpus.df) if self.corpus.df is not None else 0
            ),
        }

    def _build_state(self) -> tuple[EpistemicState, list[EpistemicLink]]:
        state = EpistemicState.model_validate(
            copy.deepcopy(self.corpus.epl.model_dump(mode="json"))
        )
        existing_ids = {artifact.id for artifact in state.artifacts}
        artifacts = (
            self._document_bundles()
            + self._metadata_bundles()
            + self._relationship_bundles()
            + self._dataframe_bundles()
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
        if self.dataframe_scope == "none" and self.corpus.df is not None:
            warnings.append(
                "DataFrame migration is disabled; rows and columns are source material, not evidence"
            )
        if self.dataframe_scope == "rows" and not self.dataframe_rows:
            warnings.append("No DataFrame rows were explicitly selected")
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
            scope=self._scope(),
            source_counts=self._source_counts(),
        )

    def apply(self, validate: bool = True) -> MigrationResult:
        relationships = self.corpus.metadata.get("relationships", [])
        if self.include_relationships and isinstance(relationships, list):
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
                scope=preview.scope,
                source_counts=preview.source_counts,
            )
        except Exception:
            self.corpus.epl = original_state
            raise
