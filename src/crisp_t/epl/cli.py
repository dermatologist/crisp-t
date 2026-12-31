import json
import os
from pathlib import Path

import click

from ..read_data import ReadData
from .confidence import ConfidenceService
from .decisions import DecisionService
from .graph import EplGraph
from .migration import LegacyMigrator
from .models import (
    Actor,
    ActorKind,
    AlternativeExplanation,
    Assumption,
    EvidenceBundle,
    Inference,
    LinkType,
    ProvenanceRecord,
)
from .monitoring import FeedbackMonitor
from .query import LineageQuery
from .registry import EplRegistry
from .validation import EplValidator
from .yaml_projection import YamlProjectSerializer


def _load_corpus(inp: str):
    path = Path(inp)
    if not path.exists():
        raise click.ClickException(f"Corpus input not found: {inp}")  # noqa: TRY003
    reader = ReadData()
    try:
        corpus = reader.read_corpus_from_json(str(path))
    except Exception as exc:
        raise click.ClickException(  # noqa: TRY003
            f"Could not load corpus: {exc}"
        ) from exc
    if corpus is None:
        raise click.ClickException("No corpus found")  # noqa: TRY003
    return corpus


def _save(corpus, save: str | None) -> None:
    if save:
        ReadData(corpus=corpus).write_corpus_to_json(save, corpus=corpus)


def _actor(actor: str | None) -> str:
    actor = actor or os.getenv("CRISP_T_ACTOR")
    if not actor:
        raise click.ClickException(  # noqa: TRY003
            "A human --actor or CRISP_T_ACTOR value is required"
        )
    return actor


def _echo_payload(payload, output_format: str) -> None:
    if output_format == "json":
        click.echo(json.dumps(payload, indent=2, default=str))
    else:
        click.echo(str(payload))


@click.group()
@click.option(
    "--inp",
    required=True,
    type=click.Path(),
    help="Corpus directory containing corpus.json",
)
@click.option(
    "--format", "output_format", type=click.Choice(["json", "text"]), default="text"
)
@click.pass_context
def cli(ctx, inp: str, output_format: str):
    ctx.ensure_object(dict)
    ctx.obj["inp"] = inp
    ctx.obj["format"] = output_format


@cli.command("init")
@click.option("--save", required=True, type=click.Path())
@click.pass_context
def init_cmd(ctx, save: str):
    corpus = _load_corpus(ctx.obj["inp"])
    report = {
        "schema_version": corpus.epl.schema_version,
        "revision": corpus.epl.revision,
    }
    _save(corpus, save)
    _echo_payload(report, ctx.obj["format"])


@cli.command("import-legacy")
@click.option("--apply", is_flag=True)
@click.option("--include-documents/--exclude-documents", default=False)
@click.option("--include-metadata/--exclude-metadata", default=False)
@click.option("--include-relationships/--exclude-relationships", default=False)
@click.option(
    "--dataframe",
    "dataframe_scope",
    type=click.Choice(["none", "columns", "rows"]),
    default="none",
)
@click.option("--dataframe-column", "dataframe_columns", multiple=True)
@click.option("--dataframe-row", "dataframe_rows", multiple=True, type=int)
@click.option("--save", type=click.Path())
@click.pass_context
def import_legacy(
    ctx,
    apply,
    include_documents,
    include_metadata,
    include_relationships,
    dataframe_scope,
    dataframe_columns,
    dataframe_rows,
    save,
):
    corpus = _load_corpus(ctx.obj["inp"])
    migrator = LegacyMigrator(
        corpus,
        include_documents=include_documents,
        include_metadata=include_metadata,
        include_relationships=include_relationships,
        dataframe_scope=dataframe_scope,
        dataframe_columns=list(dataframe_columns) or None,
        dataframe_rows=list(dataframe_rows) or None,
    )
    if apply:
        try:
            result = migrator.apply()
        except Exception as exc:
            raise click.ClickException(str(exc)) from exc
        _save(corpus, save)
        _echo_payload(result.model_dump(mode="json"), ctx.obj["format"])
    else:
        _echo_payload(migrator.preview().model_dump(mode="json"), ctx.obj["format"])


@cli.command("add")
@click.option(
    "--type",
    "artifact_type",
    type=click.Choice(["assumption", "evidence", "inference", "alternative"]),
    required=True,
)
@click.option("--actor")
@click.option("--title", required=True)
@click.option("--summary", required=True)
@click.option("--text", "statement", required=True)
@click.option("--save", type=click.Path())
@click.pass_context
def add_cmd(ctx, artifact_type, actor, title, summary, statement, save):
    actor_id = _actor(actor)
    corpus = _load_corpus(ctx.obj["inp"])
    actor_model = Actor(id=actor_id, kind=ActorKind.HUMAN)
    provenance = ProvenanceRecord(created_by=actor_model)
    registry = EplRegistry(corpus)
    if artifact_type == "assumption":
        artifact = registry.create(
            Assumption,
            title,
            summary,
            responsible_party=actor_id,
            provenance=provenance,
            statement=statement,
        )
    elif artifact_type == "evidence":
        artifact = registry.create(
            EvidenceBundle,
            title,
            summary,
            responsible_party=actor_id,
            provenance=provenance,
            references=[],
            inclusion_rationale=statement,
        )
    elif artifact_type == "alternative":
        artifact = registry.create(
            AlternativeExplanation,
            title,
            summary,
            responsible_party=actor_id,
            provenance=provenance,
            statement=statement,
        )
    else:
        artifact = registry.create(
            Inference,
            title,
            summary,
            responsible_party=actor_id,
            provenance=provenance,
            statement=statement,
        )
    _save(corpus, save)
    _echo_payload(artifact.model_dump(mode="json"), ctx.obj["format"])


@cli.command("list")
@click.pass_context
def list_cmd(ctx):
    corpus = _load_corpus(ctx.obj["inp"])
    _echo_payload(
        {
            "artifacts": [
                artifact.model_dump(mode="json") for artifact in corpus.epl.artifacts
            ],
            "links": [link.model_dump(mode="json") for link in corpus.epl.links],
            "revision": corpus.epl.revision,
        },
        ctx.obj["format"],
    )


@cli.command("show")
@click.argument("artifact_id")
@click.pass_context
def show_cmd(ctx, artifact_id: str):
    corpus = _load_corpus(ctx.obj["inp"])
    artifact = next(
        (item for item in corpus.epl.artifacts if item.id == artifact_id), None
    )
    if artifact is None:
        raise click.ClickException(  # noqa: TRY003
            f"Unknown EPL artifact: {artifact_id}"
        )
    _echo_payload(artifact.model_dump(mode="json"), ctx.obj["format"])


@cli.command("propose-inference")
@click.option("--actor")
@click.option("--title", required=True)
@click.option("--summary", required=True)
@click.option("--statement", required=True)
@click.option("--save", type=click.Path())
@click.pass_context
def propose_inference(ctx, actor, title, summary, statement, save):
    actor_id = _actor(actor)
    corpus = _load_corpus(ctx.obj["inp"])
    registry = EplRegistry(corpus)
    human = Actor(id=actor_id, kind=ActorKind.HUMAN)
    artifact = registry.create(
        Inference,
        title,
        summary,
        responsible_party=actor_id,
        provenance=ProvenanceRecord(created_by=human),
        statement=statement,
    )
    _save(corpus, save)
    _echo_payload(artifact.model_dump(mode="json"), ctx.obj["format"])


@cli.command("link")
@click.argument("source")
@click.argument("target")
@click.argument("link_type", type=click.Choice([item.value for item in LinkType]))
@click.option("--save", type=click.Path())
@click.pass_context
def link_cmd(ctx, source, target, link_type, save):
    corpus = _load_corpus(ctx.obj["inp"])
    registry = EplRegistry(corpus)
    link = registry.link(source, target, LinkType(link_type))
    _save(corpus, save)
    _echo_payload(link.model_dump(mode="json"), ctx.obj["format"])


@cli.command("challenge-inference")
@click.argument("artifact_id")
@click.option("--actor")
@click.option("--statement", required=True)
@click.option("--save", type=click.Path())
@click.pass_context
def challenge_inference(ctx, artifact_id, actor, statement, save):
    actor_id = _actor(actor)
    corpus = _load_corpus(ctx.obj["inp"])
    registry = EplRegistry(corpus)
    if registry.get(artifact_id) is None:
        raise click.ClickException(  # noqa: TRY003
            f"Unknown EPL artifact: {artifact_id}"
        )
    human = Actor(id=actor_id, kind=ActorKind.HUMAN)
    artifact = registry.create(
        AlternativeExplanation,
        f"Challenge to {artifact_id}",
        statement,
        responsible_party=actor_id,
        provenance=ProvenanceRecord(created_by=human),
        statement=statement,
    )
    registry.link(artifact.id, artifact_id, LinkType.CONSIDERS)
    _save(corpus, save)
    _echo_payload(artifact.model_dump(mode="json"), ctx.obj["format"])


@cli.command("approve")
@click.argument("artifact_id")
@click.option("--actor")
@click.option("--action", "requested_action", default="activate")
@click.option("--rationale", required=True)
@click.option("--version", "target_version", type=int)
@click.option("--save", type=click.Path())
@click.pass_context
def approve_cmd(
    ctx, artifact_id, actor, requested_action, rationale, target_version, save
):
    actor_id = _actor(actor)
    corpus = _load_corpus(ctx.obj["inp"])
    try:
        artifact = DecisionService(corpus).approve(
            artifact_id,
            requested_action=requested_action,
            rationale=rationale,
            actor=Actor(id=actor_id, kind=ActorKind.HUMAN),
            target_version=target_version,
        )
    except (PermissionError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    _save(corpus, save)
    _echo_payload(artifact.model_dump(mode="json"), ctx.obj["format"])


@cli.command("reject")
@click.argument("artifact_id")
@click.option("--actor")
@click.option("--action", "requested_action", default="reject")
@click.option("--rationale", required=True)
@click.option("--version", "target_version", type=int)
@click.option("--save", type=click.Path())
@click.pass_context
def reject_cmd(
    ctx, artifact_id, actor, requested_action, rationale, target_version, save
):
    actor_id = _actor(actor)
    corpus = _load_corpus(ctx.obj["inp"])
    try:
        artifact = DecisionService(corpus).reject(
            artifact_id,
            requested_action=requested_action,
            rationale=rationale,
            actor=Actor(id=actor_id, kind=ActorKind.HUMAN),
            target_version=target_version,
        )
    except (PermissionError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    _save(corpus, save)
    _echo_payload(artifact.model_dump(mode="json"), ctx.obj["format"])


@cli.command("supersede")
@click.argument("artifact_id")
@click.option("--summary", required=True)
@click.option("--reason", required=True)
@click.option("--save", type=click.Path())
@click.pass_context
def supersede_cmd(ctx, artifact_id, summary, reason, save):
    corpus = _load_corpus(ctx.obj["inp"])
    try:
        artifact = EplRegistry(corpus).supersede(artifact_id, summary, reason)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    _save(corpus, save)
    _echo_payload(artifact.model_dump(mode="json"), ctx.obj["format"])


@cli.command("validate")
@click.pass_context
def validate_cmd(ctx):
    corpus = _load_corpus(ctx.obj["inp"])
    report = EplValidator(corpus).validate()
    payload = {
        "valid": report.is_valid,
        "errors": [issue.message for issue in report.errors],
        "warnings": [issue.message for issue in report.warnings],
    }
    _echo_payload(payload, ctx.obj["format"])
    if report.errors:
        raise click.exceptions.Exit(1)


@cli.command("confidence")
@click.argument("artifact_id")
@click.pass_context
def confidence_cmd(ctx, artifact_id):
    corpus = _load_corpus(ctx.obj["inp"])
    try:
        result = ConfidenceService(corpus).assess(artifact_id)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    _echo_payload(result.model_dump(mode="json"), ctx.obj["format"])


@cli.command("monitor")
@click.pass_context
def monitor_cmd(ctx):
    corpus = _load_corpus(ctx.obj["inp"])
    warnings = FeedbackMonitor(corpus).monitor()
    _echo_payload([warning.__dict__ for warning in warnings], ctx.obj["format"])


@cli.command("query")
@click.argument(
    "query_name",
    type=click.Choice(
        [
            "why",
            "evidence",
            "assumptions",
            "contradictions",
            "alternatives",
            "impact",
            "history",
            "subgraph",
        ]
    ),
)
@click.argument("artifact_id")
@click.pass_context
def query_cmd(ctx, query_name, artifact_id):
    corpus = _load_corpus(ctx.obj["inp"])
    result = getattr(LineageQuery(corpus), query_name)(artifact_id)
    _echo_payload(result.__dict__, ctx.obj["format"])


@cli.command("history")
@click.argument("artifact_id")
@click.pass_context
def history_cmd(ctx, artifact_id):
    corpus = _load_corpus(ctx.obj["inp"])
    result = LineageQuery(corpus).history(artifact_id)
    _echo_payload(result.__dict__, ctx.obj["format"])


@cli.command("graph-export")
@click.option(
    "--format",
    "export_format",
    type=click.Choice(["json", "graphml", "gexf"]),
    required=True,
)
@click.option("--out", "out_path", required=True, type=click.Path())
@click.pass_context
def graph_export(ctx, export_format, out_path):
    corpus = _load_corpus(ctx.obj["inp"])
    adapter = EplGraph(corpus)
    if export_format == "json":
        adapter.export_json(out_path)
    elif export_format == "graphml":
        adapter.export_graphml(out_path)
    else:
        adapter.export_gexf(out_path)
    _echo_payload({"exported": out_path, "format": export_format}, ctx.obj["format"])


@cli.command("export-yaml")
@click.option("--out", "out_path", required=True, type=click.Path())
@click.pass_context
def export_yaml(ctx, out_path):
    corpus = _load_corpus(ctx.obj["inp"])
    report = YamlProjectSerializer(corpus).export_projection(out_path)
    _echo_payload(report.model_dump(mode="json"), ctx.obj["format"])


@cli.command("import-yaml")
@click.option("--projection", required=True, type=click.Path())
@click.option("--allow-replace", is_flag=True)
@click.option("--decision", "human_decision_id", type=str)
@click.option("--save", type=click.Path())
@click.pass_context
def import_yaml(ctx, projection, allow_replace, human_decision_id, save):
    corpus = _load_corpus(ctx.obj["inp"])
    report = YamlProjectSerializer(corpus).import_projection(
        projection,
        allow_replace=allow_replace,
        human_decision_id=human_decision_id,
    )
    if save:
        _save(corpus, save)
    _echo_payload(report.model_dump(mode="json"), ctx.obj["format"])
    if not report.success:
        raise click.exceptions.Exit(1)


@click.command()
def main():
    cli()
