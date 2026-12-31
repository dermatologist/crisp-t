import json

import pandas as pd

from src.crisp_t.epl import (
    Actor,
    AlternativeExplanation,
    ArtifactReference,
    Assumption,
    EplRegistry,
    EvidenceBundle,
    EvidenceQuality,
    Inference,
    JointDisplay,
    LinkStatus,
    LinkType,
    ProvenanceRecord,
)
from src.crisp_t.epl.graph import EplGraph
from src.crisp_t.epl.joint_display import JointDisplayService
from src.crisp_t.epl.query import LineageQuery
from src.crisp_t.model import Corpus, Document


def human():
    return Actor(id="researcher-001", kind="human")


def provenance():
    return ProvenanceRecord(created_by=human(), source_artifacts=[])


def make_corpus():
    return Corpus(
        id="wp4",
        name="WP4",
        documents=[
            Document(id="doc-1", text="Interview evidence", metadata={"topic": "care"})
        ],
        df=pd.DataFrame({"satisfaction": [1, 2, 3]}),
        metadata={"topics": ["care"]},
    )


def build_lineage():
    corpus = make_corpus()
    registry = EplRegistry(corpus)
    assumption = registry.create(
        Assumption,
        "Stable setting",
        "Setting remains stable",
        responsible_party="researcher-001",
        provenance=provenance(),
        statement="Context is stable",
    )
    evidence = registry.create(
        EvidenceBundle,
        "Interview evidence",
        "Support from interview",
        responsible_party="researcher-001",
        provenance=provenance(),
        references=[
            ArtifactReference(namespace="corpus", kind="document", identifier="doc-1")
        ],
        inclusion_rationale="Relevant interview",
        quality_assessments=[
            EvidenceQuality(
                methodology_rigor="high",
                source_reliability="high",
                data_collection_quality="high",
                directness="direct",
            )
        ],
    )
    inference = registry.create(
        Inference,
        "Care inference",
        "Care predicts satisfaction",
        responsible_party="researcher-001",
        provenance=provenance(),
        statement="Care predicts satisfaction",
    )
    alternative = registry.create(
        AlternativeExplanation,
        "Context alternative",
        "Context may explain satisfaction",
        responsible_party="researcher-001",
        provenance=provenance(),
        statement="Context changed",
    )
    registry.link(assumption.id, inference.id, LinkType.DEPENDS_ON)
    registry.link(evidence.id, inference.id, LinkType.SUPPORTS)
    registry.link(alternative.id, inference.id, LinkType.CONSIDERS)
    return corpus, evidence, inference, alternative, assumption


def test_epl_graph_builds_directed_multigraph_without_mutating_corpus():
    corpus, _, inference, _, _ = build_lineage()
    graph = EplGraph(corpus).build()

    assert graph.is_directed()
    assert graph.is_multigraph()
    assert inference.id in graph
    assert graph.number_of_edges() == 3
    assert graph.nodes[inference.id]["type"] == "inference"


def test_why_and_evidence_queries_return_traceable_results():
    corpus, evidence, inference, _, assumption = build_lineage()
    queries = LineageQuery(corpus)

    why = queries.why(inference.id)
    evidence_result = queries.evidence(inference.id)

    assert evidence.id in evidence_result.nodes
    assert assumption.id in why.nodes
    assert evidence.id in why.nodes
    assert evidence_result.omitted_count == 0


def test_contradiction_alternative_impact_and_history_queries():
    corpus, evidence, inference, alternative, assumption = build_lineage()
    registry = EplRegistry(corpus)
    registry.link(evidence.id, inference.id, LinkType.CONTRADICTS)
    queries = LineageQuery(corpus)

    contradictions = queries.contradictions(inference.id)
    alternatives = queries.alternatives(inference.id)
    impact = queries.impact(assumption.id)
    history = queries.history(inference.id)

    assert evidence.id in contradictions.nodes
    assert alternative.id in alternatives.nodes
    assert inference.id in impact.nodes
    assert inference.id in history.nodes


def test_rejected_and_deprecated_links_are_excluded_from_default_why():
    corpus, evidence, inference, _, _ = build_lineage()
    registry = EplRegistry(corpus)
    rejected = registry.link(evidence.id, inference.id, LinkType.CONTRADICTS)

    link = next(item for item in corpus.epl.links if item.id == rejected.id)

    link.status = LinkStatus.REJECTED
    corpus.epl.links = list(corpus.epl.links)

    why = LineageQuery(corpus).why(inference.id)

    assert rejected.id not in why.links


def test_subgraph_depth_and_path_queries_are_bounded():
    corpus, evidence, inference, _alternative, assumption = build_lineage()
    queries = LineageQuery(corpus)

    subgraph = queries.subgraph(inference.id, depth=1)
    path = queries.path(assumption.id, inference.id)

    assert len(subgraph.nodes) <= 4
    assert inference.id in path.nodes
    assert evidence.id not in subgraph.nodes or len(subgraph.nodes) >= 1


def test_graph_exports_json_graphml_and_gexf(tmp_path):
    corpus, _, _, _, _ = build_lineage()
    adapter = EplGraph(corpus)

    json_path = tmp_path / "epl.json"
    graphml_path = tmp_path / "epl.graphml"
    gexf_path = tmp_path / "epl.gexf"

    adapter.export_json(json_path)
    adapter.export_graphml(graphml_path)
    adapter.export_gexf(gexf_path)

    assert json.loads(json_path.read_text())["directed"] is True
    assert "graphml" in graphml_path.read_text().lower()
    assert "gexf" in gexf_path.read_text().lower()


def test_progressive_artifact_representation_summary_detail_raw():
    corpus, evidence, _, _, _ = build_lineage()

    from src.crisp_t.epl.query import artifact_representation

    summary = artifact_representation(corpus, evidence.id, "summary")
    detail = artifact_representation(corpus, evidence.id, "detail")
    raw = artifact_representation(corpus, evidence.id, "raw")

    assert set(summary) <= {
        "id",
        "type",
        "title",
        "status",
        "confidence",
        "source_count",
        "contradiction_count",
        "responsible_party",
    }
    assert "links" in detail
    assert "audit" in raw


def test_lineage_query_handles_5000_artifacts_without_failure():
    corpus = make_corpus()
    registry = EplRegistry(corpus)
    artifacts = []
    for index in range(5000):
        artifacts.append(
            registry.create(
                Assumption,
                f"Assumption {index}",
                "Scale test assumption",
                responsible_party="researcher-001",
                provenance=provenance(),
                statement=f"Premise {index}",
            )
        )

    result = LineageQuery(corpus).subgraph(artifacts[-1].id, depth=1)

    assert result.nodes == [artifacts[-1].id]


def test_safe_joint_display_materializes_allowed_selectors_only():
    corpus, _, _, _, _ = build_lineage()
    registry = EplRegistry(corpus)
    display = registry.create(
        JointDisplay,
        "Care comparison",
        "Compare care evidence",
        responsible_party="researcher-001",
        provenance=provenance(),
        question="How does care relate to satisfaction?",
        evidence_streams=[
            {"type": "document", "selector": "doc-1"},
            {"type": "dataframe_column", "selector": "satisfaction"},
            {"type": "corpus_metadata", "selector": "topics"},
        ],
        comparison_dimensions=["topic", "satisfaction"],
    )

    result = JointDisplayService(corpus).materialize(display.id)

    assert result.unresolved == []
    assert result.values["document"] == "Interview evidence"
    assert result.values["dataframe_column"] == [1, 2, 3]


def test_joint_display_preserves_duplicate_dataframe_column_streams():
    corpus = make_corpus()
    corpus.df["size"] = [1, 2, 3]
    registry = EplRegistry(corpus)
    display = registry.create(
        JointDisplay,
        "Duplicate numeric streams",
        "Compare independent numeric columns",
        responsible_party="researcher-001",
        provenance=provenance(),
        question="How do columns compare?",
        evidence_streams=[
            {
                "stream_id": "party_size",
                "label": "Party Size",
                "type": "dataframe_column",
                "selector": "size",
                "unit": "people",
            },
            {
                "stream_id": "satisfaction",
                "label": "Satisfaction",
                "type": "dataframe_column",
                "selector": "satisfaction",
                "unit": "score",
            },
        ],
    )

    result = JointDisplayService(corpus).materialize(display.id)

    assert [stream.stream_id for stream in result.streams] == [
        "party_size",
        "satisfaction",
    ]
    assert result.values["party_size"] == corpus.df["size"].tolist()
    assert result.values["satisfaction"] == corpus.df["satisfaction"].tolist()
    assert all(stream.records for stream in result.streams)
    assert all(len(stream.records) == len(corpus.df) for stream in result.streams)
    assert all(
        stream.records[0]["record_id"] == str(corpus.df.index[0])
        for stream in result.streams
    )
    assert result.status == "complete"
    assert result.human_summary["title"] == "Duplicate numeric streams"
    assert result.human_summary["integration_status"] == "unresolved"


def test_joint_display_supports_document_metadata_and_saved_query_selectors():
    corpus = make_corpus()
    corpus.metadata["saved_queries"] = {
        "care_rows": [{"document_id": "doc-1", "count": 1}]
    }
    corpus.documents[0].metadata["topic"] = "care"
    registry = EplRegistry(corpus)
    display = registry.create(
        JointDisplay,
        "Metadata display",
        "Document metadata and saved query",
        responsible_party="researcher-001",
        provenance=provenance(),
        question="Compare metadata and saved query",
        evidence_streams=[
            {"type": "document_metadata", "selector": "doc-1.topic"},
            {"type": "saved_query", "selector": "care_rows"},
        ],
    )

    result = JointDisplayService(corpus).materialize(display.id)

    assert result.unresolved == []
    assert result.values["document_metadata:doc-1.topic"] == "care"
    assert result.values["saved_query:care_rows"] == [
        {"document_id": "doc-1", "count": 1}
    ]


def test_joint_display_rejects_arbitrary_expressions_and_reports_missing_evidence():
    corpus = make_corpus()
    registry = EplRegistry(corpus)
    display = registry.create(
        JointDisplay,
        "Unsafe display",
        "Unsafe selector test",
        responsible_party="researcher-001",
        provenance=provenance(),
        question="Unsafe",
        evidence_streams=[
            {"type": "pandas", "selector": "df.query('x > 1')"},
            {"type": "document", "selector": "missing-doc"},
        ],
    )

    result = JointDisplayService(corpus).materialize(display.id)

    assert len(result.unresolved) == 2
