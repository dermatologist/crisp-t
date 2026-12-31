import hashlib
import json
from dataclasses import dataclass, field

from .models import (
    ActorKind,
    ArtifactStatus,
    BaseArtifact,
    Decision,
    EpistemicLink,
    EvidenceBundle,
    Inference,
    LinkType,
)
from .refs import resolve_artifact_reference


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    message: str
    target: str | None = None
    severity: str = "error"


@dataclass
class ValidationReport:
    errors: list[ValidationIssue] = field(default_factory=list)
    warnings: list[ValidationIssue] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not self.errors


class EplValidator:
    def __init__(self, corpus):
        self.corpus = corpus

    def validate(self) -> ValidationReport:
        report = ValidationReport()
        state = self.corpus.epl
        artifacts = {artifact.id: artifact for artifact in state.artifacts}

        artifact_ids = [artifact.id for artifact in state.artifacts]
        if len(artifact_ids) != len(set(artifact_ids)):
            report.errors.append(
                ValidationIssue(
                    "duplicate-artifact", "Duplicate EPL artifact IDs exist"
                )
            )

        link_ids = [link.id for link in state.links]
        if len(link_ids) != len(set(link_ids)):
            report.errors.append(
                ValidationIssue("duplicate-link", "Duplicate EPL link IDs exist")
            )

        for artifact in state.artifacts:
            self._validate_artifact(artifact, artifacts, report)

        for link in state.links:
            self._validate_link(link, artifacts, report)

        self._validate_cycles(state.links, report)
        return report

    def _validate_artifact(  # noqa: C901
        self,
        artifact: BaseArtifact,
        artifacts: dict[str, BaseArtifact],
        report: ValidationReport,
    ) -> None:
        if not artifact.responsible_party:
            report.errors.append(
                ValidationIssue(
                    "missing-responsible-party",
                    f"Artifact {artifact.id} has no responsible party",
                    artifact.id,
                )
            )

        if not artifact.provenance.created_by:
            report.errors.append(
                ValidationIssue(
                    "missing-provenance",
                    f"Artifact {artifact.id} has no provenance actor",
                    artifact.id,
                )
            )

        if isinstance(artifact, EvidenceBundle):
            for reference in artifact.references:
                resolved = resolve_artifact_reference(self.corpus, reference)
                if resolved is None:
                    report.errors.append(
                        ValidationIssue(
                            "unresolved-reference",
                            f"Evidence reference {reference.locator} is missing or unresolved",
                            artifact.id,
                        )
                    )
                elif reference.sha256:
                    source_value = resolved
                    if hasattr(source_value, "model_dump"):
                        source_value = source_value.model_dump(mode="json")
                    encoded = json.dumps(
                        source_value, sort_keys=True, default=str
                    ).encode("utf-8")
                    digest = hashlib.sha256(encoded).hexdigest()
                    if digest != reference.sha256:
                        report.errors.append(
                            ValidationIssue(
                                "hash-mismatch",
                                f"Reference {reference.locator} no longer matches its recorded SHA-256",
                                artifact.id,
                            )
                        )

        if isinstance(artifact, Inference) and artifact.status in {
            ArtifactStatus.VALIDATED,
            ArtifactStatus.ACTIVE,
        }:
            has_supported_link = any(
                (link.target == artifact.id or link.source == artifact.id)
                and link.type == LinkType.SUPPORTS
                for link in self.corpus.epl.links
            )
            if not artifact.supported_by and not has_supported_link:
                report.errors.append(
                    ValidationIssue(
                        "missing-evidence",
                        f"Inference {artifact.id} is {artifact.status.value} but has no evidence",
                        artifact.id,
                    )
                )

            if artifact.status == ArtifactStatus.ACTIVE:
                if artifact.confidence is None:
                    report.errors.append(
                        ValidationIssue(
                            "missing-confidence",
                            f"Active inference {artifact.id} has no confidence assessment",
                            artifact.id,
                        )
                    )

                has_alternative = any(
                    (link.target == artifact.id and link.source.startswith("ALT-"))
                    or (link.source == artifact.id and link.target.startswith("ALT-"))
                    for link in self.corpus.epl.links
                    if link.type == LinkType.CONSIDERS
                )
                if (
                    artifact.confidence
                    and artifact.confidence.label == "high"
                    and not has_alternative
                ):
                    has_approved_explanation = any(
                        isinstance(item, Decision)
                        and item.target == artifact.id
                        and item.decision == "approve"
                        for item in artifacts.values()
                    )
                    if not has_approved_explanation:
                        report.errors.append(
                            ValidationIssue(
                                "missing-high-confidence-alternative",
                                f"High-confidence inference {artifact.id} needs an alternative or approved rationale",
                                artifact.id,
                            )
                        )

        if artifact.status in {ArtifactStatus.VALIDATED, ArtifactStatus.ACTIVE}:
            if artifact.provenance.created_by.kind != ActorKind.HUMAN:
                report.errors.append(
                    ValidationIssue(
                        "non-human-responsibility",
                        f"Protected artifact {artifact.id} is not human responsible",
                        artifact.id,
                    )
                )

            if artifact.status == ArtifactStatus.ACTIVE:
                if artifact.confidence is None:
                    report.errors.append(
                        ValidationIssue(
                            "missing-confidence",
                            f"Active inference {artifact.id} has no confidence assessment",
                            artifact.id,
                        )
                    )
                has_alternative = any(
                    (link.target == artifact.id and link.source.startswith("ALT-"))
                    or (link.source == artifact.id and link.target.startswith("ALT-"))
                    for link in self.corpus.epl.links
                    if link.type == LinkType.CONSIDERS
                )
                if (
                    artifact.confidence
                    and artifact.confidence.label == "high"
                    and not has_alternative
                ):
                    has_approved_explanation = any(
                        isinstance(item, Decision)
                        and item.target == artifact.id
                        and item.decision == "approve"
                        for item in artifacts.values()
                    )
                    if not has_approved_explanation:
                        report.errors.append(
                            ValidationIssue(
                                "missing-high-confidence-alternative",
                                f"High-confidence inference {artifact.id} needs an alternative or approved rationale",
                                artifact.id,
                            )
                        )

        if (
            artifact.status in {ArtifactStatus.VALIDATED, ArtifactStatus.ACTIVE}
            and artifact.responsible_party
        ):
            actor = artifact.provenance.created_by
            if actor.kind != ActorKind.HUMAN:
                report.errors.append(
                    ValidationIssue(
                        "non-human-responsibility",
                        f"Protected artifact {artifact.id} is not human responsible",
                        artifact.id,
                    )
                )

    def _validate_link(
        self,
        link: EpistemicLink,
        artifacts: dict[str, BaseArtifact],
        report: ValidationReport,
    ) -> None:
        source = artifacts.get(link.source)
        target = artifacts.get(link.target)
        if source is None or target is None:
            report.errors.append(
                ValidationIssue(
                    "dangling-link",
                    f"Dangling EPL link {link.id}: source={link.source}, target={link.target}",
                    link.id,
                )
            )
            return

        if link.source == link.target:
            report.errors.append(
                ValidationIssue(
                    "self-link", f"EPL link {link.id} is a self-link", link.id
                )
            )

        if not self._supported_pair(link.type, source, target):
            report.errors.append(
                ValidationIssue(
                    "unsupported-link-pair",
                    f"Link type {link.type.value} is unsupported for {source.type} -> {target.type}",
                    link.id,
                )
            )

    def _supported_pair(
        self,
        link_type: LinkType,
        source: BaseArtifact,
        target: BaseArtifact,
    ) -> bool:
        if link_type in {LinkType.SUPPORTS, LinkType.CONTRADICTS}:
            return source.type in {
                "evidence_bundle",
                "alternative",
                "proposition",
                "assumption",
            } and target.type in {"proposition", "inference", "assumption"}
        if link_type == LinkType.DERIVED_FROM:
            return target.type in {"proposition", "inference", "construct"}
        if link_type == LinkType.DEPENDS_ON:
            return source.type in {
                "construct",
                "proposition",
                "inference",
                "assumption",
                "theory_path",
            } and target.type in {
                "proposition",
                "inference",
                "assumption",
                "theory_path",
            }
        if link_type == LinkType.REFINES:
            return target.type in {
                "construct",
                "proposition",
                "inference",
                "assumption",
            }
        if link_type == LinkType.CONSIDERS:
            return source.type in {
                "alternative",
                "inference",
                "decision",
            } and target.type in {"alternative", "inference", "decision"}
        if link_type == LinkType.MATERIALIZES:
            return source.type == "joint_display" and target.type in {
                "evidence_bundle",
                "inference",
                "theory_path",
            }
        return False

    def _validate_cycles(
        self,
        links: list[EpistemicLink],
        report: ValidationReport,
    ) -> None:
        graph: dict[str, list[str]] = {}
        for link in links:
            if link.type in {LinkType.DEPENDS_ON, LinkType.DERIVED_FROM}:
                graph.setdefault(link.source, []).append(link.target)

        def visit(node: str, path: set[str]) -> bool:
            if node in path:
                return True
            path = {*path, node}
            return any(visit(child, path) for child in graph.get(node, []))

        for start in graph:
            if visit(start, set()):
                report.errors.append(
                    ValidationIssue(
                        "dependency-cycle",
                        f"Dependency or derivation cycle detected at {start}",
                        start,
                    )
                )
                break
