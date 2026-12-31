import copy
from pathlib import Path

from pydantic import BaseModel, Field
from ruamel.yaml import YAML

from .models import (
    AgentAction,
    AlternativeExplanation,
    Assumption,
    Construct,
    Decision,
    EpistemicState,
    EvidenceBundle,
    Inference,
    JointDisplay,
    Proposition,
    TheoryPath,
)

ARTIFACT_DIRS = {
    "assumption": "assumptions",
    "construct": "constructs",
    "evidence_bundle": "evidence",
    "proposition": "propositions",
    "inference": "inferences",
    "alternative": "alternatives",
    "joint_display": "joint_displays",
    "theory_path": "theory_paths",
    "agent_action": "agent_actions",
    "decision": "decisions",
}

ARTIFACT_MODELS = {
    "assumption": Assumption,
    "construct": Construct,
    "evidence_bundle": EvidenceBundle,
    "proposition": Proposition,
    "inference": Inference,
    "alternative": AlternativeExplanation,
    "joint_display": JointDisplay,
    "theory_path": TheoryPath,
    "agent_action": AgentAction,
    "decision": Decision,
}


class YamlExportReport(BaseModel):
    artifact_count: int = 0
    link_count: int = 0
    artifact_ids: list[str] = Field(default_factory=list)


class YamlImportReport(BaseModel):
    success: bool = True
    imported_artifact_count: int = 0
    imported_link_count: int = 0
    conflicts: list[dict] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class YamlProjectSerializer:
    def __init__(self, corpus):
        self.corpus = corpus

    def _yaml(self):
        yaml = YAML()
        yaml.preserve_quotes = True
        yaml.indent(mapping=2, sequence=4, offset=2)
        return yaml

    def export_projection(self, project_dir) -> YamlExportReport:
        project_dir = Path(project_dir)
        epl_dir = project_dir / "epl"
        epl_dir.mkdir(parents=True, exist_ok=True)

        artifact_ids = []
        for artifact_type, directory_name in ARTIFACT_DIRS.items():
            directory = epl_dir / directory_name
            directory.mkdir(parents=True, exist_ok=True)

            matching = [
                artifact
                for artifact in self.corpus.epl.artifacts
                if artifact.type == artifact_type
            ]
            expected_names = {f"{artifact.id}.yaml" for artifact in matching}
            for stale in directory.glob("*.yaml"):
                if stale.name not in expected_names:
                    stale.unlink()

            for artifact in matching:
                path = directory / f"{artifact.id}.yaml"
                payload = artifact.model_dump(mode="json")
                payload = {"schema_version": "3.1", **payload}

                yaml = self._yaml()
                existing = None
                if path.exists():
                    try:
                        existing = yaml.load(path)
                    except Exception:
                        existing = None

                if isinstance(existing, dict):
                    existing.clear()
                    existing.update(payload)
                    document = existing
                else:
                    document = payload

                with path.open("w", encoding="utf-8") as stream:
                    yaml.dump(document, stream)
                artifact_ids.append(artifact.id)

        yaml = self._yaml()
        links_payload = [link.model_dump(mode="json") for link in self.corpus.epl.links]
        with (epl_dir / "links.yaml").open("w", encoding="utf-8") as stream:
            yaml.dump({"schema_version": "3.1", "links": links_payload}, stream)

        policy_payload = self.corpus.epl.policy.model_dump(mode="json")
        with (epl_dir / "policy.yaml").open("w", encoding="utf-8") as stream:
            yaml.dump({"schema_version": "3.1", **policy_payload}, stream)

        return YamlExportReport(
            artifact_count=len(artifact_ids),
            link_count=len(links_payload),
            artifact_ids=sorted(artifact_ids),
        )

    def _load_mapping(self, path: Path):
        yaml = self._yaml()
        try:
            with path.open("r", encoding="utf-8") as stream:
                payload = yaml.load(stream)
        except Exception as exc:
            return None, [f"Could not parse {path}: {exc}"]
        if not isinstance(payload, dict):
            return None, [f"Expected a YAML mapping in {path}"]
        return payload, []

    def _validate_artifact_payload(self, payload: dict, path: Path):
        schema_version = payload.pop("schema_version", "3.1")
        if schema_version != "3.1":
            return None, [f"Unsupported schema_version '{schema_version}' in {path}"]

        artifact_type = payload.get("type")
        model = ARTIFACT_MODELS.get(artifact_type)
        if model is None:
            return None, [f"Unknown EPL artifact type '{artifact_type}' in {path}"]

        unknown = sorted(set(payload) - set(model.model_fields))
        if unknown:
            return None, [f"Unknown schema fields in {path}: {', '.join(unknown)}"]

        try:
            artifact = model.model_validate(payload)
        except Exception as exc:
            return None, [f"Invalid artifact in {path}: {exc}"]
        return artifact, []

    def import_projection(  # noqa: C901
        self,
        project_dir,
        allow_replace: bool = False,
        human_decision_id: str | None = None,
    ) -> YamlImportReport:
        project_dir = Path(project_dir)
        epl_dir = project_dir / "epl"
        if not epl_dir.exists():
            return YamlImportReport(
                success=False, errors=[f"Projection directory not found: {epl_dir}"]
            )

        errors = []
        artifacts = []
        artifact_ids = set()

        for _artifact_type, directory_name in ARTIFACT_DIRS.items():
            directory = epl_dir / directory_name
            if not directory.exists():
                continue
            for path in sorted(directory.glob("*.yaml")):
                payload, parse_errors = self._load_mapping(path)
                if parse_errors:
                    errors.extend(parse_errors)
                    continue
                payload = copy.deepcopy(dict(payload))
                artifact, validation_errors = self._validate_artifact_payload(
                    payload, path
                )
                if validation_errors:
                    errors.extend(validation_errors)
                    continue
                if artifact.id in artifact_ids:
                    errors.append(f"Duplicate EPL artifact ID: {artifact.id}")
                artifact_ids.add(artifact.id)
                artifacts.append(artifact)

        links_path = epl_dir / "links.yaml"
        links = []
        if links_path.exists():
            payload, parse_errors = self._load_mapping(links_path)
            if parse_errors:
                errors.extend(parse_errors)
            else:
                schema_version = payload.pop("schema_version", "3.1")
                if schema_version != "3.1":
                    errors.append(
                        f"Unsupported links schema_version '{schema_version}'"
                    )
                unknown = set(payload) - {"links"}
                if unknown:
                    errors.append(
                        f"Unknown schema fields in {links_path}: {', '.join(sorted(unknown))}"
                    )
                from .models import EpistemicLink

                for link_payload in payload.get("links", []):
                    unknown = sorted(
                        set(link_payload) - set(EpistemicLink.model_fields)
                    )
                    if unknown:
                        errors.append(
                            f"Unknown schema fields in {links_path}: {', '.join(unknown)}"
                        )
                        continue
                    try:
                        links.append(EpistemicLink.model_validate(link_payload))
                    except Exception as exc:
                        errors.append(f"Invalid link in {links_path}: {exc}")

        policy = self.corpus.epl.policy
        policy_path = epl_dir / "policy.yaml"
        if policy_path.exists():
            payload, parse_errors = self._load_mapping(policy_path)
            if parse_errors:
                errors.extend(parse_errors)
            else:
                schema_version = payload.pop("schema_version", "3.1")
                if schema_version != "3.1":
                    errors.append(
                        f"Unsupported policy schema_version '{schema_version}'"
                    )
                from .models import EpistemicPolicy

                unknown = set(payload) - set(EpistemicPolicy.model_fields)
                if unknown:
                    errors.append(
                        f"Unknown schema fields in {policy_path}: {', '.join(sorted(unknown))}"
                    )
                else:
                    try:
                        policy = EpistemicPolicy.model_validate(payload)
                    except Exception as exc:
                        errors.append(f"Invalid policy in {policy_path}: {exc}")

        link_ids = [link.id for link in links]
        if len(link_ids) != len(set(link_ids)):
            errors.append("Duplicate EPL link ID")

        if errors:
            return YamlImportReport(success=False, errors=errors)

        conflicts = []
        existing = {artifact.id: artifact for artifact in self.corpus.epl.artifacts}
        for artifact in artifacts:
            if artifact.id in existing:
                existing_payload = existing[artifact.id].model_dump(mode="json")
                incoming_payload = artifact.model_dump(mode="json")
                if existing_payload != incoming_payload:
                    conflicts.append(
                        {
                            "artifact_id": artifact.id,
                            "existing_version": existing[artifact.id].version,
                            "incoming_version": artifact.version,
                            "resolution": (
                                "replace_requires_allow_replace"
                                if not allow_replace
                                else "replace"
                            ),
                        }
                    )
                else:
                    conflicts.append(
                        {
                            "artifact_id": artifact.id,
                            "existing_version": existing[artifact.id].version,
                            "incoming_version": artifact.version,
                            "resolution": "identical",
                        }
                    )

        differing_conflicts = [
            conflict
            for conflict in conflicts
            if conflict["resolution"]
            in {
                "replace_requires_allow_replace",
                "replace",
            }
        ]

        if differing_conflicts and not allow_replace:
            return YamlImportReport(
                success=False,
                imported_artifact_count=len(artifacts),
                imported_link_count=len(links),
                conflicts=conflicts,
                errors=[
                    "Existing artifacts differ; replacement requires allow_replace=True and a human decision"
                ],
            )

        if differing_conflicts and allow_replace:
            from .models import Decision

            decision = next(
                (
                    artifact
                    for artifact in self.corpus.epl.artifacts
                    if isinstance(artifact, Decision)
                    and artifact.id == human_decision_id
                    and artifact.decision == "approve"
                ),
                None,
            )
            if decision is None:
                return YamlImportReport(
                    success=False,
                    conflicts=conflicts,
                    errors=[
                        "YAML replacement requires an existing approved human Decision"
                    ],
                )

            approved_targets = {
                conflict["artifact_id"] for conflict in differing_conflicts
            }
            if decision.target not in approved_targets:
                return YamlImportReport(
                    success=False,
                    conflicts=conflicts,
                    errors=[
                        "The approved human Decision does not cover all YAML replacement targets"
                    ],
                )

        incoming_changed = (
            artifacts != self.corpus.epl.artifacts
            or links != self.corpus.epl.links
            or policy != self.corpus.epl.policy
        )
        next_state = EpistemicState(
            schema_version="3.1",
            revision=self.corpus.epl.revision + (1 if incoming_changed else 0),
            artifacts=artifacts,
            links=links,
            audit_events=copy.deepcopy(self.corpus.epl.audit_events),
            policy=policy,
        )
        original_state = copy.deepcopy(self.corpus.epl)
        self.corpus.epl = next_state

        from .validation import EplValidator

        validation = EplValidator(self.corpus).validate()
        if not validation.is_valid:
            self.corpus.epl = original_state
            return YamlImportReport(
                success=False,
                conflicts=conflicts,
                errors=[issue.message for issue in validation.errors],
            )

        if differing_conflicts:
            from .models import AuditEvent

            for conflict in differing_conflicts:
                sequence = len(self.corpus.epl.audit_events) + 1
                self.corpus.epl.audit_events.append(
                    AuditEvent(
                        id=f"EVT-{sequence:04d}",
                        sequence_number=sequence,
                        actor=decision.provenance.created_by,
                        action="replace_yaml",
                        target_artifact=conflict["artifact_id"],
                        target_version=conflict["incoming_version"],
                        result="accepted",
                    )
                )

        return YamlImportReport(
            success=True,
            imported_artifact_count=len(artifacts),
            imported_link_count=len(links),
            conflicts=conflicts,
        )
