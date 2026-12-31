import pandas as pd

from src.crisp_t.epl import (
    Actor,
    AlternativeExplanation,
    ArtifactReference,
    ArtifactStatus,
    Assumption,
    EplRegistry,
    EvidenceBundle,
    EvidenceQuality,
    Inference,
    LinkType,
    ProvenanceRecord,
)
from src.crisp_t.epl.confidence import ConfidenceService
from src.crisp_t.epl.decisions import DecisionService
from src.crisp_t.epl.monitoring import FeedbackMonitor
from src.crisp_t.model import Corpus


def human(actor_id="researcher-001"):
    return Actor(id=actor_id, kind="human", name="Researcher")


def provenance(actor=None):
    return ProvenanceRecord(created_by=actor or human(), source_artifacts=[])


def make_corpus():
    return Corpus(id="wp3", name="WP3", documents=[], df=pd.DataFrame())


def make_inference(corpus):
    registry = EplRegistry(corpus)
    return registry.create(
        Inference,
        "Retention inference",
        "Participation may predict retention",
        responsible_party="researcher-001",
        provenance=provenance(),
        statement="Participation predicts retention",
    )


def test_heuristic_boundaries_and_insufficient_unknown_quality():
    corpus = make_corpus()
    inference = make_inference(corpus)

    result = ConfidenceService(corpus).assess(inference.id)

    assert result.score == 0.0
    assert result.label == "low"
    assert any("insufficient_assessment" in warning for warning in result.warnings)


def test_heuristic_high_confidence_requires_quality_and_alternative():
    corpus = make_corpus()
    registry = EplRegistry(corpus)
    inference = make_inference(corpus)

    evidence = []
    for index in range(3):
        evidence.append(
            registry.create(
                EvidenceBundle,
                f"Evidence {index}",
                "Strong evidence",
                responsible_party="researcher-001",
                provenance=ProvenanceRecord(
                    created_by=human(),
                    source_artifacts=[
                        ArtifactReference(
                            namespace="external",
                            kind="doi",
                            identifier=f"10.1000/test-{index}",
                        )
                    ],
                    extraction_method=f"method-{index % 2}",
                ),
                references=[
                    ArtifactReference(
                        namespace="corpus",
                        kind="document" if index < 2 else "dataframe_column",
                        identifier="doc-1" if index < 2 else "satisfaction",
                    )
                ],
                inclusion_rationale="Included",
                quality_assessments=[
                    EvidenceQuality(
                        methodology_rigor="high",
                        source_reliability="high",
                        data_collection_quality="high",
                        directness="direct",
                    )
                ],
            )
        )
        registry.link(evidence[-1].id, inference.id, LinkType.SUPPORTS)

    alternative = registry.create(
        AlternativeExplanation,
        "Context alternative",
        "Possible competing explanation",
        responsible_party="researcher-001",
        provenance=provenance(),
        statement="Context changed",
    )
    registry.link(alternative.id, inference.id, LinkType.CONSIDERS)

    result = ConfidenceService(corpus).assess(inference.id)

    assert result.score >= 0.70
    assert result.label == "high"


def test_confidence_history_is_append_only_and_override_is_recorded():
    corpus = make_corpus()
    inference = make_inference(corpus)
    service = ConfidenceService(corpus)

    first = service.assess(inference.id)
    service.set_manual(
        inference.id, human(), "human review", label="moderate", score=0.55
    )

    updated = corpus.epl.artifacts[0]
    assert len(updated.confidence_history) == 2
    assert updated.confidence_history[0].method == "heuristic_v1"
    assert updated.confidence_history[-1].method == "human"
    assert updated.confidence_history[-1].override is True
    assert first.score == 0.0


def test_ai_cannot_approve_and_human_decision_requires_current_version():
    corpus = make_corpus()
    inference = make_inference(corpus)
    inference.status = ArtifactStatus.UNDER_REVIEW
    decisions = DecisionService(corpus)

    try:
        decisions.approve(
            inference.id,
            requested_action="validate",
            rationale="AI approval",
            actor=Actor(id="ai-1", kind="ai"),
        )
        raise AssertionError("AI approval should fail")  # noqa: TRY003
    except PermissionError:
        pass

    try:
        decisions.approve(
            inference.id,
            requested_action="validate",
            rationale="Human approval",
            actor=human(),
            target_version=999,
        )
        raise AssertionError("stale approval should fail")  # noqa: TRY003
    except ValueError as exc:
        assert "stale" in str(exc).lower()
    assert inference.status == ArtifactStatus.UNDER_REVIEW


def test_human_decision_activates_inference_and_records_audit():
    corpus = make_corpus()
    inference = make_inference(corpus)
    inference.status = ArtifactStatus.UNDER_REVIEW
    registry = EplRegistry(corpus)
    evidence = registry.create(
        EvidenceBundle,
        "Supporting evidence",
        "Source-linked evidence",
        responsible_party="researcher-001",
        provenance=provenance(),
        references=[],
        inclusion_rationale="Relevant evidence",
    )
    registry.link(evidence.id, inference.id, LinkType.SUPPORTS)

    decision = DecisionService(corpus).approve(
        inference.id,
        requested_action="activate",
        rationale="Evidence and alternatives reviewed",
        actor=human(),
        target_version=1,
    )

    assert decision.status == ArtifactStatus.ACTIVE
    assert any(event.action == "approve" for event in corpus.epl.audit_events)


def test_assumption_deprecation_is_blocked_without_human_decision():
    corpus = make_corpus()
    registry = EplRegistry(corpus)
    assumption = registry.create(
        Assumption,
        "Stable setting",
        "Premise",
        responsible_party="researcher-001",
        provenance=provenance(),
        statement="No external change",
        status=ArtifactStatus.ACTIVE,
    )

    try:
        registry.deprecate(assumption.id, reason="Context changed")
        raise AssertionError("protected deprecation should fail")  # noqa: TRY003
    except PermissionError:
        pass


def test_monitor_reports_assumption_drift_for_dependent_active_artifacts():
    corpus = make_corpus()
    registry = EplRegistry(corpus)
    assumption = registry.create(
        Assumption,
        "Stable context",
        "Context premise",
        responsible_party="researcher-001",
        provenance=provenance(),
        statement="Context is stable",
        status=ArtifactStatus.ACTIVE,
        dependent_artifact_ids=["INF-001"],
    )

    warnings = FeedbackMonitor(corpus).monitor()

    assert any(warning.code == "assumption-drift" for warning in warnings)
    assert assumption.id == "ASSUMP-001"


def test_divergence_monitor_warns_when_confidence_rises_without_evidence_change():
    corpus = make_corpus()
    inference = make_inference(corpus)
    service = ConfidenceService(corpus)
    service.set_manual(inference.id, human(), "Initial", label="low", score=0.20)

    result = service.set_manual(
        inference.id, human(), "Review", label="high", score=0.90
    )

    warnings = FeedbackMonitor(corpus).monitor()
    assert any("evidence" in warning.message.lower() for warning in warnings)
    assert result.label == "high"
