import json

import pandas as pd
from click.testing import CliRunner

from src.crisp_t.epl.cli import cli
from src.crisp_t.mcp.tools.epl_tools import get_epl_tools, handle_epl_tool_call
from src.crisp_t.model import Corpus, Document


def make_corpus():
    return Corpus(id="wp6", name="WP6", documents=[], df=pd.DataFrame())


def test_cli_list_empty_with_json_format(tmp_path):
    import json as std_json

    corpus_path = tmp_path / "corpus"
    corpus_path.mkdir()
    (corpus_path / "corpus.json").write_text(
        std_json.dumps(
            make_corpus().model_dump(mode="json", exclude={"df", "visualization"})
        ),
        encoding="utf-8",
    )

    result = CliRunner().invoke(
        cli, ["--inp", str(corpus_path), "--format", "json", "list"]
    )

    assert result.exit_code == 0
    assert json.loads(result.output)["artifacts"] == []


def test_cli_propose_inference_requires_actor_and_saves(tmp_path):
    corpus_path = tmp_path / "corpus"
    corpus_path.mkdir()
    corpus_path.joinpath("corpus.json").write_text(
        make_corpus().model_dump_json(exclude={"df", "visualization"}),
        encoding="utf-8",
    )

    runner = CliRunner()
    missing_actor = runner.invoke(
        cli,
        [
            "--inp",
            str(corpus_path),
            "propose-inference",
            "--title",
            "Pattern",
            "--summary",
            "A pattern",
            "--statement",
            "Care predicts retention",
            "--save",
            str(corpus_path),
        ],
    )
    assert missing_actor.exit_code != 0

    created = runner.invoke(
        cli,
        [
            "--inp",
            str(corpus_path),
            "propose-inference",
            "--actor",
            "researcher-001",
            "--title",
            "Pattern",
            "--summary",
            "A pattern",
            "--statement",
            "Care predicts retention",
            "--save",
            str(corpus_path),
        ],
    )
    assert created.exit_code == 0


def test_cli_command_surface_includes_plan_commands():
    from src.crisp_t.epl.cli import cli

    commands = set(cli.commands)
    assert {
        "init",
        "import-legacy",
        "add",
        "list",
        "show",
        "link",
        "challenge-inference",
        "approve",
        "reject",
        "supersede",
        "validate",
        "confidence",
        "monitor",
        "query",
        "history",
        "export-yaml",
        "import-yaml",
        "graph-export",
    } <= commands


def test_cli_rejects_unknown_or_missing_subcommand():
    result = CliRunner().invoke(cli, ["unknown"])
    assert result.exit_code != 0


def test_mcp_aggregator_discovers_epl_tools():
    from src.crisp_t.mcp.tools import get_all_tools

    names = {tool.name for tool in get_all_tools()}
    assert "propose_inference" in names
    assert "request_decision" in names


def test_mcp_tools_do_not_expose_approval_operations():
    names = {tool.name for tool in get_epl_tools()}

    assert "propose_assumption" in names
    assert "propose_inference" in names
    assert "challenge_inference" in names
    assert "create_evidence_bundle" in names
    assert "trace_lineage" in names
    assert "validate_epl" in names
    assert "approve" not in names
    assert "reject" not in names


def test_mcp_migrate_legacy_supports_preview_and_explicit_apply():
    corpus = Corpus(
        id="wp6-migration",
        name="WP6 migration",
        documents=[Document(id="doc-1", text="Source text")],
        df=pd.DataFrame({"satisfaction": [1, 2]}),
        metadata={"relationships": []},
    )

    preview = handle_epl_tool_call(
        "migrate_legacy",
        {
            "include_documents": True,
            "include_metadata": False,
            "include_relationships": False,
            "dataframe_scope": "none",
        },
        corpus,
    )
    assert "migration-candidate" in preview[0].text

    result = handle_epl_tool_call(
        "migrate_legacy",
        {
            "apply": True,
            "include_documents": True,
            "include_metadata": False,
            "include_relationships": False,
            "dataframe_scope": "rows",
            "dataframe_rows": [1],
        },
        corpus,
    )
    assert "artifact_count" in result[0].text
    assert any(
        artifact.tags == ["legacy-migration", "migration-candidate", "dataframe-row"]
        for artifact in corpus.epl.artifacts
    )


def test_mcp_propose_inference_records_ai_actor_and_warnings():
    corpus = make_corpus()

    response = handle_epl_tool_call(
        "propose_inference",
        {
            "title": "Pattern",
            "summary": "A proposed pattern",
            "statement": "Care predicts retention",
            "actor_id": "ai-1",
        },
        corpus,
    )

    assert len(corpus.epl.artifacts) == 1
    assert corpus.epl.artifacts[0].provenance.created_by.kind.value == "ai"
    assert "proposed" in response[0].text.lower()


def test_mcp_request_decision_does_not_mutate_or_approve():
    corpus = make_corpus()
    _propose = handle_epl_tool_call(
        "propose_inference",
        {
            "title": "Pattern",
            "summary": "A proposed pattern",
            "statement": "Care predicts retention",
            "actor_id": "ai-1",
        },
        corpus,
    )

    artifact_count_after_proposal = len(corpus.epl.artifacts)
    target_status = corpus.epl.artifacts[0].status

    response = handle_epl_tool_call(
        "request_decision",
        {
            "artifact_id": "INF-001",
            "requested_action": "activate",
            "rationale": "Please review",
            "actor_id": "ai-1",
        },
        corpus,
    )

    assert (
        "decision" in response[0].text.lower() or "pending" in response[0].text.lower()
    )
    assert len(corpus.epl.artifacts) == artifact_count_after_proposal
    assert corpus.epl.artifacts[0].status == target_status
