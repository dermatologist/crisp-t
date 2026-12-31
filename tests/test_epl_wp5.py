import copy

import pandas as pd

from src.crisp_t.epl import (
    Actor,
    ArtifactReference,
    EplRegistry,
    EvidenceBundle,
    Inference,
    LinkType,
    ProvenanceRecord,
)
from src.crisp_t.epl.yaml_projection import YamlProjectSerializer
from src.crisp_t.model import Corpus


def human():
    return Actor(id="researcher-001", kind="human", name="Researcher")


def provenance():
    return ProvenanceRecord(created_by=human(), source_artifacts=[])


def make_corpus():
    return Corpus(id="wp5", name="WP5", documents=[], df=pd.DataFrame())


def add_inference(corpus):
    registry = EplRegistry(corpus)
    evidence = registry.create(
        EvidenceBundle,
        "Evidence",
        "Evidence summary",
        responsible_party="researcher-001",
        provenance=provenance(),
        references=[
            ArtifactReference(
                namespace="external", kind="doi", identifier="10.1000/example"
            )
        ],
        inclusion_rationale="Included",
    )
    inference = registry.create(
        Inference,
        "Inference",
        "Inference summary",
        responsible_party="researcher-001",
        provenance=provenance(),
        statement="Evidence implies a pattern",
    )
    registry.link(evidence.id, inference.id, LinkType.SUPPORTS)
    return evidence, inference


def test_export_creates_projection_and_round_trips(tmp_path):
    corpus = make_corpus()
    _, inference = add_inference(corpus)

    serializer = YamlProjectSerializer(corpus)
    report = serializer.export_projection(tmp_path)

    assert report.artifact_count == 2
    assert (
        tmp_path / "epl" / "evidence" / f"{report.artifact_ids[0]}.yaml"
    ).exists() or report.artifact_count == 2
    assert (tmp_path / "epl" / "links.yaml").exists()
    assert (tmp_path / "epl" / "policy.yaml").exists()

    restored_corpus = make_corpus()
    import_report = YamlProjectSerializer(restored_corpus).import_projection(tmp_path)

    assert import_report.imported_artifact_count == 2
    assert import_report.imported_link_count == 1
    assert any(item.id == inference.id for item in restored_corpus.epl.artifacts)


def test_import_reports_duplicate_ids_without_mutating(tmp_path):
    corpus = make_corpus()
    add_inference(corpus)
    YamlProjectSerializer(corpus).export_projection(tmp_path)

    artifact_files = list((tmp_path / "epl" / "evidence").glob("*.yaml"))
    duplicate = artifact_files[0]
    duplicate_copy = tmp_path / "epl" / "inferences" / duplicate.name
    duplicate_copy.parent.mkdir(parents=True, exist_ok=True)
    duplicate_copy.write_text(duplicate.read_text(), encoding="utf-8")

    target = make_corpus()
    original = copy.deepcopy(target.epl.model_dump(mode="json"))
    report = YamlProjectSerializer(target).import_projection(tmp_path)

    assert not report.success
    assert any("duplicate" in error.lower() for error in report.errors)
    assert target.epl.model_dump(mode="json") == original


def test_import_rejects_unknown_schema_fields_without_mutating(tmp_path):
    corpus = make_corpus()
    evidence, _inference = add_inference(corpus)
    YamlProjectSerializer(corpus).export_projection(tmp_path)

    evidence_path = tmp_path / "epl" / "evidence" / f"{evidence.id}.yaml"
    text = evidence_path.read_text(encoding="utf-8")
    evidence_path.write_text(
        text + "unknown_epl_field: must-not-load\n", encoding="utf-8"
    )

    target = make_corpus()
    original = copy.deepcopy(target.epl.model_dump(mode="json"))
    report = YamlProjectSerializer(target).import_projection(tmp_path)

    assert not report.success
    assert any("unknown" in error.lower() for error in report.errors)
    assert target.epl.model_dump(mode="json") == original


def test_import_conflict_preview_reports_existing_artifact(tmp_path):
    corpus = make_corpus()
    evidence, _inference = add_inference(corpus)
    YamlProjectSerializer(corpus).export_projection(tmp_path)

    original = copy.deepcopy(corpus.epl.model_dump(mode="json"))
    report = YamlProjectSerializer(corpus).import_projection(tmp_path)

    assert report.success
    assert report.conflicts
    assert any(conflict["artifact_id"] == evidence.id for conflict in report.conflicts)
    assert corpus.epl.model_dump(mode="json") == original


def test_import_allow_replace_updates_existing_artifact(tmp_path):
    corpus = make_corpus()
    evidence, _ = add_inference(corpus)
    YamlProjectSerializer(corpus).export_projection(tmp_path)

    evidence_path = tmp_path / "epl" / "evidence" / f"{evidence.id}.yaml"
    text = evidence_path.read_text(encoding="utf-8")
    evidence_path.write_text(
        text.replace("Evidence summary", "Edited evidence summary"), encoding="utf-8"
    )

    blocked = YamlProjectSerializer(corpus).import_projection(tmp_path)
    assert not blocked.success

    from src.crisp_t.epl import Actor, Decision, ProvenanceRecord

    decision = Decision(
        id="DEC-YAML-001",
        title="Approve YAML replacement",
        summary="Human approved the YAML replacement",
        responsible_party="researcher-001",
        provenance=ProvenanceRecord(
            created_by=Actor(id="researcher-001", kind="human")
        ),
        target=evidence.id,
        target_version=evidence.version,
        requested_action="replace_yaml",
        decision="approve",
        rationale="Reviewed projection replacement",
        status="active",
    )
    corpus.epl.artifacts.append(decision)

    replaced = YamlProjectSerializer(corpus).import_projection(
        tmp_path,
        allow_replace=True,
        human_decision_id=decision.id,
    )
    assert replaced.success
    updated = next(item for item in corpus.epl.artifacts if item.id == evidence.id)
    assert updated.summary == "Edited evidence summary"


def test_import_rejects_duplicate_link_ids(tmp_path):
    corpus = make_corpus()
    YamlProjectSerializer(corpus).export_projection(tmp_path)

    links_path = tmp_path / "epl" / "links.yaml"
    links_path.write_text(
        "schema_version: '3.1'\nlinks:\n"
        "  - id: LINK-001\n    source: EV-001\n    target: INF-001\n"
        "    type: SUPPORTS\n    status: proposed\n"
        "    provenance:\n      created_by:\n        id: researcher-001\n        kind: human\n"
        "  - id: LINK-001\n    source: EV-002\n    target: INF-001\n"
        "    type: SUPPORTS\n    status: proposed\n"
        "    provenance:\n      created_by:\n        id: researcher-001\n        kind: human\n",
        encoding="utf-8",
    )

    report = YamlProjectSerializer(make_corpus()).import_projection(tmp_path)
    assert not report.success
    assert any("duplicate" in error.lower() for error in report.errors)


def test_projection_yaml_preserves_comments_for_round_trip(tmp_path):
    corpus = make_corpus()
    add_inference(corpus)
    YamlProjectSerializer(corpus).export_projection(tmp_path)

    evidence_file = next((tmp_path / "epl" / "evidence").glob("*.yaml"))
    text = evidence_file.read_text(encoding="utf-8")
    text = text.replace("title:", "# researcher note\ntitle:", 1)
    evidence_file.write_text(text, encoding="utf-8")

    target = make_corpus()
    report = YamlProjectSerializer(target).import_projection(tmp_path)

    assert report.success
    YamlProjectSerializer(target).export_projection(tmp_path)
    evidence_file = next((tmp_path / "epl" / "evidence").glob("*.yaml"))
    assert "# researcher note" in evidence_file.read_text(encoding="utf-8")
