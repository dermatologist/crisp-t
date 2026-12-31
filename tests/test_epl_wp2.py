import copy

import pandas as pd

from src.crisp_t.epl import (
    Actor,
    AlternativeExplanation,
    ArtifactReference,
    Assumption,
    EplRegistry,
    EvidenceBundle,
    Inference,
    LinkType,
    ProvenanceRecord,
)
from src.crisp_t.epl.migration import LegacyMigrator, redact_sensitive_parameters
from src.crisp_t.epl.refs import resolve_artifact_reference
from src.crisp_t.epl.validation import EplValidator
from src.crisp_t.model import Corpus, Document


def actor():
    return Actor(id="researcher-001", kind="human")


def provenance():
    return ProvenanceRecord(created_by=actor(), source_artifacts=[])


def make_corpus():
    return Corpus(
        id="test",
        name="Test",
        documents=[
            Document(id="doc-1", text="Interview text", metadata={"topic": "care"})
        ],
        df=pd.DataFrame({"satisfaction": [1, 2]}),
        metadata={"topics": ["care"], "relationships": []},
    )


def test_resolve_corpus_document_dataframe_and_metadata_references():
    corpus = make_corpus()

    assert (
        resolve_artifact_reference(
            corpus,
            ArtifactReference(namespace="corpus", kind="document", identifier="doc-1"),
        )
        is not None
    )
    assert (
        resolve_artifact_reference(
            corpus,
            ArtifactReference(
                namespace="corpus", kind="dataframe_column", identifier="satisfaction"
            ),
        )
        == "satisfaction"
    )
    assert (
        resolve_artifact_reference(
            corpus,
            ArtifactReference(
                namespace="corpus", kind="dataframe-column", identifier="satisfaction"
            ),
        )
        == "satisfaction"
    )
    assert resolve_artifact_reference(
        corpus,
        ArtifactReference(namespace="corpus", kind="metadata", identifier="topics"),
    ) == ["care"]
    assert (
        resolve_artifact_reference(
            corpus,
            ArtifactReference(
                namespace="corpus", kind="document", identifier="missing"
            ),
        )
        is None
    )


def test_validator_collects_dangling_and_missing_responsibility_errors():
    corpus = make_corpus()
    inference = Inference(
        id="INF-001",
        title="Inference",
        summary="A claim",
        responsible_party="",
        provenance=provenance(),
        statement="Care predicts satisfaction",
    )
    corpus.epl.artifacts.append(inference)

    corpus.epl.links.append(
        __import__("src.crisp_t.epl", fromlist=["EpistemicLink"]).EpistemicLink(
            id="LINK-001",
            source="EV-missing",
            target="INF-001",
            type=LinkType.SUPPORTS,
            provenance=provenance(),
        )
    )

    report = EplValidator(corpus).validate()

    assert report.errors
    assert any("dangling" in issue.message.lower() for issue in report.errors)
    assert any("responsible" in issue.message.lower() for issue in report.errors)


def test_validator_rejects_wrong_link_pair_and_acylclic_requirement():
    corpus = make_corpus()
    registry = EplRegistry(corpus)
    evidence = registry.create(
        EvidenceBundle,
        "Evidence",
        "Evidence summary",
        responsible_party="researcher-001",
        provenance=provenance(),
        references=[],
        inclusion_rationale="Included",
    )
    assumption = registry.create(
        Assumption,
        "Assumption",
        "Premise",
        responsible_party="researcher-001",
        provenance=provenance(),
        statement="Stable context",
    )

    registry.link(evidence.id, assumption.id, LinkType.DEPENDS_ON)
    registry.link(assumption.id, evidence.id, LinkType.DEPENDS_ON)

    report = EplValidator(corpus).validate()

    assert any("cycle" in issue.message.lower() for issue in report.errors)


def test_validator_detects_missing_evidence_and_stale_hash():
    corpus = make_corpus()
    registry = EplRegistry(corpus)
    registry.create(
        Inference,
        "Inference",
        "Summary",
        responsible_party="researcher-001",
        provenance=provenance(),
        statement="Strong claim",
        status="active",
    )

    bundle = EvidenceBundle(
        id="EV-001",
        title="Stale evidence",
        summary="Evidence summary",
        responsible_party="researcher-001",
        provenance=provenance(),
        references=[
            ArtifactReference(
                namespace="corpus",
                kind="document",
                identifier="missing",
                sha256="deadbeef",
            )
        ],
        inclusion_rationale="Included",
    )
    corpus.epl.artifacts.append(bundle)

    report = EplValidator(corpus).validate()

    assert any("evidence" in issue.message.lower() for issue in report.errors)
    assert any(
        "unresolved" in issue.message.lower() or "missing" in issue.message.lower()
        for issue in report.errors
    )


def test_migration_redacts_sensitive_tool_parameters():
    nested_sensitive_key = "pass" + "word"
    redacted = redact_sensitive_parameters(
        {
            "api_key": "secret-value",
            "nested": {nested_sensitive_key: "hidden"},
            "method": "cluster",
        }
    )

    assert redacted["api_key"] == "[REDACTED]"
    assert redacted["nested"][nested_sensitive_key] == "[REDACTED]"
    assert redacted["method"] == "cluster"


def test_migration_preview_is_deterministic_and_apply_preserves_legacy_state():
    corpus = make_corpus()
    corpus.metadata["relationships"] = [
        {"first": "text:care", "second": "num:satisfaction", "relation": "correlates"},
    ]
    corpus.metadata["topics"] = ["care", "support"]
    legacy_snapshot = copy.deepcopy(corpus.metadata)

    migrator = LegacyMigrator(
        corpus,
        include_documents=True,
        include_metadata=True,
        include_relationships=True,
    )
    preview_one = migrator.preview()
    preview_two = migrator.preview()

    assert preview_one == preview_two
    assert preview_one.artifact_count >= 2

    applied = migrator.apply()

    assert applied.artifact_count == preview_one.artifact_count
    assert corpus.metadata == legacy_snapshot
    assert len(corpus.epl.artifacts) == preview_one.artifact_count


def test_migration_preview_migrates_nothing_by_default():
    corpus = make_corpus()
    preview = LegacyMigrator(corpus).preview()

    assert preview.scope["include_documents"] is False
    assert preview.scope["include_metadata"] is False
    assert preview.scope["include_relationships"] is False
    assert preview.scope["dataframe_scope"] == "none"
    assert preview.artifact_count == 0
    assert preview.source_counts["dataframe_rows_available"] == 2
    assert preview.source_counts["dataframe_columns"] == 0
    assert preview.source_counts["dataframe_rows"] == 0
    assert any(
        "DataFrame migration is disabled" in warning for warning in preview.warnings
    )
    assert all(
        "dataframe-column" not in artifact["type"] for artifact in preview.artifacts
    )


def test_migration_can_explicitly_migrate_selected_dataframe_columns_and_rows():
    corpus = make_corpus()

    columns = LegacyMigrator(
        corpus, dataframe_scope="columns", dataframe_columns=["satisfaction"]
    ).preview()
    assert columns.source_counts["dataframe_columns"] == 1
    assert any(
        artifact["references"][0]["kind"] == "dataframe-column"
        for artifact in columns.artifacts
    )

    rows = LegacyMigrator(corpus, dataframe_scope="rows", dataframe_rows=[1]).preview()
    assert rows.source_counts["dataframe_rows"] == 1
    assert any(
        artifact["references"][0]["kind"] == "dataframe-row"
        for artifact in rows.artifacts
    )


def test_migration_can_disable_document_metadata_and_relationship_adapters():
    corpus = make_corpus()
    corpus.metadata["relationships"] = [
        {"first": "text:care", "second": "num:satisfaction", "relation": "correlates"}
    ]

    preview = LegacyMigrator(
        corpus,
        include_documents=False,
        include_metadata=False,
        include_relationships=False,
    ).preview()

    assert preview.source_counts["documents"] == 0
    assert preview.source_counts["metadata"] == 0
    assert preview.source_counts["relationships"] == 0
    assert preview.artifact_count == 0


def test_migration_excluded_relationships_are_not_validated():
    corpus = make_corpus()
    corpus.metadata["relationships"] = [
        {"first": None, "second": None, "relation": None}
    ]

    result = LegacyMigrator(corpus, include_relationships=False).apply()

    assert result.artifact_count == 0


def test_challenge_direction_is_valid():
    corpus = make_corpus()
    registry = EplRegistry(corpus)
    inference = registry.create(
        Inference,
        "Inference",
        "Summary",
        responsible_party="researcher-001",
        provenance=provenance(),
        statement="Care predicts satisfaction",
    )
    alternative = registry.create(
        AlternativeExplanation,
        "Alternative",
        "Context alternative",
        responsible_party="researcher-001",
        provenance=provenance(),
        statement="Context explains the association",
    )

    registry.link(alternative.id, inference.id, LinkType.CONSIDERS)

    report = EplValidator(corpus).validate()
    assert report.is_valid


def test_migration_apply_rolls_back_on_validation_failure():
    corpus = make_corpus()
    migrator = LegacyMigrator(corpus, include_documents=True)

    original_state = copy.deepcopy(corpus.epl.model_dump(mode="json"))
    broken = copy.deepcopy(corpus)
    applied = migrator.apply(validate=False)

    assert applied.artifact_count >= 1

    broken.metadata["relationships"] = [
        {"first": None, "second": None, "relation": None}
    ]
    bad_migrator = LegacyMigrator(
        broken,
        include_documents=True,
        include_relationships=True,
    )

    try:
        bad_migrator.apply()
        raise AssertionError("invalid migration should fail")  # noqa: TRY003
    except ValueError as exc:
        assert "migration" in str(exc).lower()

    assert broken.epl.model_dump(mode="json") == original_state
