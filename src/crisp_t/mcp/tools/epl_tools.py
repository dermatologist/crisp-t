import json

from mcp.types import TextContent, Tool

from ...epl.models import (
    Actor,
    ActorKind,
    AlternativeExplanation,
    Assumption,
    EvidenceBundle,
    Inference,
    LinkType,
    ProvenanceRecord,
)
from ...epl.query import LineageQuery
from ...epl.registry import EplRegistry
from ...epl.validation import EplValidator


def get_epl_tools() -> list[Tool]:
    actor_property = {
        "type": "string",
        "description": "Explicit AI, tool, or human actor ID claimed in provenance",
    }
    return [
        Tool(
            name="propose_assumption",
            description="Propose an EPL assumption",
            input_schema={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "summary": {"type": "string"},
                    "statement": {"type": "string"},
                    "actor_id": actor_property,
                },
                "required": ["title", "statement", "actor_id"],
            },
        ),
        Tool(
            name="propose_inference",
            description="Propose an EPL inference without approval",
            input_schema={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "summary": {"type": "string"},
                    "statement": {"type": "string"},
                    "actor_id": actor_property,
                },
                "required": ["title", "statement", "actor_id"],
            },
        ),
        Tool(
            name="challenge_inference",
            description="Create an alternative explanation that challenges an inference",
            input_schema={
                "type": "object",
                "properties": {
                    "artifact_id": {"type": "string"},
                    "statement": {"type": "string"},
                    "actor_id": actor_property,
                },
                "required": ["artifact_id", "statement", "actor_id"],
            },
        ),
        Tool(
            name="create_evidence_bundle",
            description="Create a typed EPL evidence bundle",
            input_schema={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "summary": {"type": "string"},
                    "inclusion_rationale": {"type": "string"},
                    "actor_id": actor_property,
                },
                "required": ["title", "inclusion_rationale", "actor_id"],
            },
        ),
        Tool(
            name="generate_joint_display",
            description="Create an executable EPL joint display specification",
            input_schema={
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "evidence_streams": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "type": {"type": "string"},
                                "selector": {"type": "string"},
                                "stream_id": {"type": "string"},
                                "label": {"type": "string"},
                                "role": {
                                    "type": "string",
                                    "enum": [
                                        "qualitative",
                                        "numeric",
                                        "context",
                                        "artifact",
                                    ],
                                },
                                "unit": {"type": "string"},
                                "datatype": {"type": "string"},
                                "join_key": {"type": "string"},
                                "aggregation": {"type": "string"},
                                "description": {"type": "string"},
                            },
                            "required": ["type", "selector"],
                        },
                    },
                    "comparison_dimensions": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "integration_status": {
                        "type": "string",
                        "enum": [
                            "convergence",
                            "complementarity",
                            "expansion",
                            "explanation",
                            "development",
                            "sampling",
                            "contradiction",
                            "unresolved",
                        ],
                    },
                    "unit_of_analysis": {"type": "string"},
                    "linkage": {"type": "object"},
                    "desired_output_fields": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "meta_inference": {"type": "string"},
                    "actor_id": actor_property,
                },
                "required": ["question", "actor_id"],
            },
        ),
        Tool(
            name="trace_lineage",
            description="Trace evidence, contradiction, assumption, alternative, or impact lineage",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "enum": [
                            "why",
                            "evidence",
                            "assumptions",
                            "contradictions",
                            "alternatives",
                            "impact",
                            "history",
                        ],
                    },
                    "artifact_id": {"type": "string"},
                },
                "required": ["query", "artifact_id"],
            },
        ),
        Tool(
            name="build_theory_path",
            description="Create a theory path artifact",
            input_schema={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "scope": {"type": "string"},
                    "artifact_ids": {"type": "array", "items": {"type": "string"}},
                    "actor_id": actor_property,
                },
                "required": ["title", "actor_id"],
            },
        ),
        Tool(
            name="detect_assumption_drift",
            description="Report deterministic assumption drift warnings",
            input_schema={"type": "object", "properties": {}},
        ),
        Tool(
            name="assess_confidence",
            description="Assess inference confidence with the heuristic",
            input_schema={
                "type": "object",
                "properties": {"artifact_id": {"type": "string"}},
                "required": ["artifact_id"],
            },
        ),
        Tool(
            name="validate_epl",
            description="Validate EPL IDs, references, links, and evidence",
            input_schema={"type": "object", "properties": {}},
        ),
        Tool(
            name="migrate_legacy",
            description="Preview or apply scoped opt-in migration of legacy corpus sources into EPL candidate bundles",
            input_schema={
                "type": "object",
                "properties": {
                    "apply": {"type": "boolean", "default": False},
                    "include_documents": {"type": "boolean", "default": False},
                    "include_metadata": {"type": "boolean", "default": False},
                    "include_relationships": {"type": "boolean", "default": False},
                    "dataframe_scope": {
                        "type": "string",
                        "enum": ["none", "columns", "rows"],
                        "default": "none",
                    },
                    "dataframe_columns": {"type": "array", "items": {"type": "string"}},
                    "dataframe_rows": {"type": "array", "items": {"type": "integer"}},
                },
            },
        ),
        Tool(
            name="request_decision",
            description="Request a human-only protected decision; no approval is performed",
            input_schema={
                "type": "object",
                "properties": {
                    "artifact_id": {"type": "string"},
                    "requested_action": {"type": "string"},
                    "rationale": {"type": "string"},
                    "actor_id": actor_property,
                },
                "required": [
                    "artifact_id",
                    "requested_action",
                    "rationale",
                    "actor_id",
                ],
            },
        ),
    ]


def _response(payload) -> list[TextContent]:
    text = (
        payload
        if isinstance(payload, str)
        else json.dumps(payload, indent=2, default=str)
    )
    return [TextContent(type="text", text=text)]


def _actor(arguments: dict) -> Actor:
    actor_id = arguments.get("actor_id")
    if not actor_id:
        raise ValueError("actor_id is required")  # noqa: TRY003
    kind = arguments.get("actor_kind", "ai")
    try:
        actor_kind = ActorKind(kind)
    except ValueError:
        actor_kind = ActorKind.AI
    return Actor(id=actor_id, kind=actor_kind)


def handle_epl_tool_call(name: str, arguments: dict, corpus):  # noqa: C901
    epl_names = {
        "propose_assumption",
        "propose_inference",
        "challenge_inference",
        "create_evidence_bundle",
        "generate_joint_display",
        "trace_lineage",
        "build_theory_path",
        "detect_assumption_drift",
        "assess_confidence",
        "validate_epl",
        "migrate_legacy",
        "request_decision",
    }
    if name not in epl_names:
        return None
    if corpus is None:
        return _response("Error: No corpus loaded")

    try:
        registry = EplRegistry(corpus)

        if name == "propose_assumption":
            actor = _actor(arguments)
            if actor.kind == ActorKind.HUMAN:
                actor = Actor(id=actor.id, kind=ActorKind.HUMAN)
            artifact = registry.create(
                Assumption,
                arguments["title"],
                arguments.get("summary", ""),
                responsible_party=actor.id,
                provenance=ProvenanceRecord(created_by=actor),
                statement=arguments["statement"],
            )
            if actor.kind == ActorKind.HUMAN:
                return _response(
                    {"status": "proposed", "artifact": artifact.model_dump(mode="json")}
                )
            return _response(
                {
                    "status": "proposed",
                    "artifact": artifact.model_dump(mode="json"),
                    "approval_required": True,
                }
            )

        if name == "propose_inference":
            actor = _actor(arguments)
            artifact = registry.create(
                Inference,
                arguments["title"],
                arguments.get("summary", ""),
                responsible_party=actor.id,
                provenance=ProvenanceRecord(created_by=actor),
                statement=arguments["statement"],
            )
            return _response(
                {"status": "proposed", "artifact": artifact.model_dump(mode="json")}
            )

        if name == "challenge_inference":
            actor = _actor(arguments)
            target = registry.get(arguments["artifact_id"])
            if target is None:
                return _response(
                    {"error": f"Unknown EPL artifact: {arguments['artifact_id']}"}
                )
            artifact = registry.create(
                AlternativeExplanation,
                f"Challenge to {target.id}",
                arguments["statement"],
                responsible_party=actor.id,
                provenance=ProvenanceRecord(created_by=actor),
                statement=arguments["statement"],
            )
            registry.link(artifact.id, target.id, LinkType.CONSIDERS)
            return _response(
                {"status": "proposed", "artifact": artifact.model_dump(mode="json")}
            )

        if name == "create_evidence_bundle":
            actor = _actor(arguments)
            artifact = registry.create(
                EvidenceBundle,
                arguments["title"],
                arguments.get("summary", ""),
                responsible_party=actor.id,
                provenance=ProvenanceRecord(created_by=actor),
                references=[],
                inclusion_rationale=arguments["inclusion_rationale"],
            )
            return _response(
                {"status": "proposed", "artifact": artifact.model_dump(mode="json")}
            )

        if name == "trace_lineage":
            queries = LineageQuery(corpus)
            query_name = arguments["query"]
            artifact_id = arguments["artifact_id"]
            query = getattr(queries, query_name)
            result = query(artifact_id)
            return _response(result)

        if name == "validate_epl":
            report = EplValidator(corpus).validate()
            return _response(
                {
                    "valid": report.is_valid,
                    "errors": [issue.message for issue in report.errors],
                    "warnings": [issue.message for issue in report.warnings],
                }
            )

        if name == "migrate_legacy":
            from ...epl.migration import LegacyMigrator

            migrator = LegacyMigrator(
                corpus,
                include_documents=arguments.get("include_documents", False),
                include_metadata=arguments.get("include_metadata", False),
                include_relationships=arguments.get("include_relationships", False),
                dataframe_scope=arguments.get("dataframe_scope", "none"),
                dataframe_columns=arguments.get("dataframe_columns"),
                dataframe_rows=arguments.get("dataframe_rows"),
            )
            if arguments.get("apply", False):
                result = migrator.apply()
                return _response(result.model_dump(mode="json"))
            return _response(migrator.preview().model_dump(mode="json"))

        if name == "request_decision":
            if registry.get(arguments["artifact_id"]) is None:
                return _response(
                    {"error": f"Unknown EPL artifact: {arguments['artifact_id']}"}
                )
            return _response(
                {
                    "status": "pending_human_decision",
                    "artifact_id": arguments["artifact_id"],
                    "requested_action": arguments["requested_action"],
                    "rationale": arguments["rationale"],
                    "approval_performed": False,
                }
            )

        if name == "assess_confidence":
            from ...epl.confidence import ConfidenceService

            result = ConfidenceService(corpus).assess(arguments["artifact_id"])
            return _response(result.model_dump(mode="json"))

        if name == "detect_assumption_drift":
            from ...epl.monitoring import FeedbackMonitor

            warnings = FeedbackMonitor(corpus).monitor()
            return _response([warning.__dict__ for warning in warnings])

        if name == "generate_joint_display":
            from ...epl.models import JointDisplay

            actor = _actor(arguments)
            artifact = registry.create(
                JointDisplay,
                "Joint display",
                arguments["question"],
                responsible_party=actor.id,
                provenance=ProvenanceRecord(created_by=actor),
                question=arguments["question"],
                evidence_streams=arguments.get("evidence_streams", []),
                comparison_dimensions=arguments.get("comparison_dimensions", []),
                desired_output_fields=arguments.get("desired_output_fields", []),
                meta_inference=arguments.get("meta_inference"),
                integration_status=arguments.get("integration_status", "unresolved"),
                unit_of_analysis=arguments.get("unit_of_analysis"),
                linkage=arguments.get("linkage", {}),
            )
            return _response(
                {"status": "proposed", "artifact": artifact.model_dump(mode="json")}
            )

        if name == "build_theory_path":
            from ...epl.models import TheoryPath

            actor = _actor(arguments)
            artifact = registry.create(
                TheoryPath,
                arguments["title"],
                arguments.get("scope", ""),
                responsible_party=actor.id,
                provenance=ProvenanceRecord(created_by=actor),
                artifact_ids=arguments.get("artifact_ids", []),
                edge_ids=[],
                scope=arguments.get("scope"),
            )
            return _response(
                {"status": "proposed", "artifact": artifact.model_dump(mode="json")}
            )

        return None  # noqa: TRY300
    except Exception as exc:
        return _response({"error": str(exc)})
