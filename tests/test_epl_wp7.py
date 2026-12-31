import copy
import json

import pandas as pd

from src.crisp_t.epl import Actor, Assumption, EplRegistry, ProvenanceRecord
from src.crisp_t.model import Corpus
from src.crisp_t.read_data import ReadData


def test_pre31_json_loads_empty_epl(tmp_path):
    legacy = {
        "id": "legacy",
        "name": "Legacy",
        "description": None,
        "score": None,
        "documents": [],
        "metadata": {
            "relationships": [
                {"first": "text:a", "second": "num:b", "relation": "correlates"}
            ]
        },
    }
    (tmp_path / "corpus.json").write_text(json.dumps(legacy), encoding="utf-8")

    corpus = ReadData().read_corpus_from_json(str(tmp_path))

    assert corpus.epl.schema_version == "3.1"
    assert corpus.epl.artifacts == []
    assert corpus.metadata["relationships"] == legacy["metadata"]["relationships"]


def test_save_reload_preserves_epl_metadata_relationship_and_df(tmp_path):
    corpus = Corpus(
        id="compat",
        name="Compatibility",
        documents=[],
        df=pd.DataFrame({"score": [1, 2]}),
        metadata={
            "relationships": [
                {"first": "text:a", "second": "num:score", "relation": "correlates"}
            ],
            "graph": {"nodes": ["existing"]},
        },
    )
    registry = EplRegistry(corpus)
    registry.create(
        Assumption,
        "Stable setting",
        "A premise",
        responsible_party="researcher-001",
        provenance=ProvenanceRecord(
            created_by=Actor(id="researcher-001", kind="human")
        ),
        statement="No external change",
    )

    ReadData(corpus=corpus).write_corpus_to_json(str(tmp_path), corpus=corpus)
    restored = ReadData().read_corpus_from_json(str(tmp_path))

    assert restored.df.to_dict() == {"score": {0: 1, 1: 2}}
    assert restored.metadata["relationships"] == corpus.metadata["relationships"]
    assert restored.metadata["graph"] == corpus.metadata["graph"]
    assert len(restored.epl.artifacts) == 1
    assert restored.epl.artifacts[0].id == "ASSUMP-001"


def test_docs_markdown_contains_evidence_workflow():
    with open("README.md", encoding="utf-8") as file:
        readme = file.read()
    with open("docs/MCP_SERVER.md", encoding="utf-8") as file:
        mcp = file.read()
    with open("notes/INSTRUCTION.md", encoding="utf-8") as file:
        instruction = file.read()
    with open("docs/DEMO.md", encoding="utf-8") as file:
        demo = file.read()

    combined = "\n".join([readme, mcp, instruction, demo])
    assert "crisp-epl" in combined
    assert "Epistemic" in combined or "EPL" in combined


def test_migration_documented_without_data_loss(tmp_path):
    corpus = Corpus(
        id="migration",
        name="Migration",
        documents=[],
        df=pd.DataFrame(),
        metadata={
            "relationships": [
                {"first": "text:a", "second": "num:b", "relation": "correlates"}
            ]
        },
    )
    snapshot = copy.deepcopy(corpus.metadata)

    from src.crisp_t.epl.migration import LegacyMigrator

    scope = {
        "include_documents": True,
        "include_metadata": True,
        "include_relationships": True,
    }
    preview = LegacyMigrator(corpus, **scope).preview()
    result = LegacyMigrator(corpus, **scope).apply()

    assert preview.artifact_count == result.artifact_count
    assert corpus.metadata == snapshot
