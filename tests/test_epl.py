import pandas as pd

from src.crisp_t.epl import (
    Actor,
    AgentAction,
    AlternativeExplanation,
    ArtifactReference,
    Assumption,
    BaseArtifact,
    Construct,
    Decision,
    EpistemicState,
    EplRegistry,
    EvidenceBundle,
    Inference,
    JointDisplay,
    LinkType,
    Proposition,
    ProvenanceRecord,
    TheoryPath,
    parse_artifact_reference,
)
from src.crisp_t.model.corpus import Corpus
from src.crisp_t.read_data import ReadData


def utc_actor(actor_id="researcher-001"):
    return Actor(id=actor_id, kind="human", name="Researcher")


def make_corpus():
    return Corpus(id="test-corpus", name="Test", documents=[], df=pd.DataFrame())


def make_provenance(actor=None):
    return ProvenanceRecord(created_by=actor or utc_actor(), source_artifacts=[])


def test_legacy_corpus_gets_empty_epistemic_state():
    corpus = Corpus.model_validate({"id": "legacy", "documents": []})

    assert corpus.epl == EpistemicState()


def test_registry_creates_all_artifact_types_and_round_trips():
    corpus = make_corpus()
    registry = EplRegistry(corpus)
    actor = utc_actor()

    artifacts = [
        registry.create(
            Assumption,
            "Budget assumption",
            "A premise",
            responsible_party="researcher-001",
            provenance=make_provenance(actor),
            statement="No change",
        ),
        registry.create(
            Construct,
            "Engagement",
            "Concept",
            responsible_party="researcher-001",
            provenance=make_provenance(actor),
            definition="Sustained participation",
            indicators=["attendance"],
        ),
        registry.create(
            EvidenceBundle,
            "Survey evidence",
            "A bounded bundle",
            responsible_party="researcher-001",
            provenance=make_provenance(actor),
            references=[],
            inclusion_rationale="Included",
            exclusion_rationale="Excluded",
        ),
        registry.create(
            JointDisplay,
            "Comparison",
            "A display",
            responsible_party="researcher-001",
            provenance=make_provenance(actor),
            question="How compare?",
            evidence_streams=[],
            comparison_dimensions=[],
        ),
        registry.create(
            TheoryPath,
            "Main path",
            "A path",
            responsible_party="researcher-001",
            provenance=make_provenance(actor),
            artifact_ids=[],
            edge_ids=[],
        ),
        registry.create(
            Proposition,
            "Retained proposition",
            "A claim",
            responsible_party="researcher-001",
            provenance=make_provenance(actor),
            statement="Retention is associated with participation",
            scope="Pilot cohort",
            conditions=[],
        ),
        registry.create(
            Decision,
            "Approval",
            "A review",
            responsible_party="researcher-001",
            provenance=make_provenance(actor),
            target="INF-001",
            requested_action="activate",
            decision="approve",
            rationale="Evidence is adequate",
            alternatives_considered=[],
        ),
        registry.create(
            AgentAction,
            "Recorded action",
            "A tool action",
            responsible_party="system",
            provenance=make_provenance(Actor(id="tool-1", kind="tool")),
            actor=Actor(id="tool-1", kind="tool"),
            action_type="summarize",
            inputs={},
            outputs={},
        ),
        registry.create(
            AlternativeExplanation,
            "Alternative",
            "A competing explanation",
            responsible_party="researcher-001",
            provenance=make_provenance(actor),
            statement="Context changed",
            evidence=[],
            testing_strategy="Compare cohorts",
        ),
    ]

    payload = corpus.model_dump_json(exclude={"df", "visualization"})
    restored = Corpus.model_validate_json(payload)

    assert len(restored.epl.artifacts) == len(artifacts)
    assert all(isinstance(item, BaseArtifact) for item in restored.epl.artifacts)
    assert restored.epl.revision == len(artifacts)


def test_registry_mutations_increment_version_revision_and_audit():
    corpus = make_corpus()
    registry = EplRegistry(corpus)
    actor = utc_actor()
    assumption = registry.create(
        Assumption,
        "Stable setting",
        "A stable setting premise",
        responsible_party="researcher-001",
        provenance=make_provenance(actor),
        statement="Nothing external changes",
    )

    updated = registry.supersede(
        assumption.id, "Revised premise", reason="Context changed"
    )

    assert updated.version == 2
    assert updated.summary == "Revised premise"
    assert corpus.epl.revision == 2
    assert len(corpus.epl.audit_events) == 2


def test_registry_rejects_duplicate_and_dangling_ids():
    corpus = make_corpus()
    registry = EplRegistry(corpus)
    actor = utc_actor()

    assumption = registry.create(
        Assumption,
        "Assumption",
        "A premise",
        responsible_party="researcher-001",
        provenance=make_provenance(actor),
        statement="Premise",
    )

    assert registry.get(assumption.id) == assumption
    assert registry.get("missing") is None

    try:
        registry.link("missing", assumption.id, LinkType.DEPENDS_ON)
        raise AssertionError("dangling link should fail")  # noqa: TRY003
    except ValueError as exc:
        assert "dangling" in str(exc).lower()


def test_link_rejects_duplicate_and_self_links():
    corpus = make_corpus()
    registry = EplRegistry(corpus)
    actor = utc_actor()
    assumption = registry.create(
        Assumption,
        "A",
        "A",
        responsible_party="researcher-001",
        provenance=make_provenance(actor),
        statement="P",
    )

    try:
        registry.link(assumption.id, assumption.id, LinkType.SUPPORTS)
        raise AssertionError("self-link should fail")  # noqa: TRY003
    except ValueError as exc:
        assert "self-link" in str(exc).lower()


def test_artifact_reference_round_trip_and_parser():
    ref = parse_artifact_reference("epl:artifact:INF-001")

    assert ref == ArtifactReference(
        namespace="epl", kind="artifact", identifier="INF-001"
    )
    assert ref.locator == "epl:artifact:INF-001"


def test_read_data_json_persistence_preserves_epl(tmp_path):
    corpus = make_corpus()
    registry = EplRegistry(corpus)
    registry.create(
        Inference,
        "Persistence check",
        "Must survive JSON save and load",
        responsible_party="researcher-001",
        provenance=make_provenance(),
        statement="The EPL state is authoritative",
    )

    writer = ReadData(corpus=corpus)
    writer.write_corpus_to_json(str(tmp_path), corpus=corpus)

    reader = ReadData()
    restored = reader.read_corpus_from_json(str(tmp_path))
    assert len(restored.epl.artifacts) == 1
    assert isinstance(restored.epl.artifacts[0], Inference)


def test_inference_round_trip():
    corpus = make_corpus()
    registry = EplRegistry(corpus)
    registry.create(
        Inference,
        "Observed pattern",
        "Pattern summary",
        responsible_party="researcher-001",
        provenance=make_provenance(),
        statement="Participation predicts retention",
        supported_by=["EV-001"],
        challenged_by=[],
        alternatives=[],
    )

    restored = Corpus.model_validate_json(
        corpus.model_dump_json(exclude={"df", "visualization"})
    )
    assert isinstance(restored.epl.artifacts[0], Inference)
    assert restored.epl.artifacts[0].supported_by == ["EV-001"]
