from pydantic import BaseModel, Field, model_validator


class ArtifactReference(BaseModel):
    namespace: str = Field(description="Reference namespace")
    kind: str = Field(description="Existing or EPL object kind")
    identifier: str = Field(description="Stable object identifier")
    locator: str = Field(default="", description="Stable canonical locator")
    version: int | None = Field(default=None, description="Optional artifact version")
    sha256: str | None = Field(
        default=None, description="Optional SHA-256 integrity hash"
    )

    @model_validator(mode="after")
    def build_locator(self):
        if not self.locator:
            self.locator = f"{self.namespace}:{self.kind}:{self.identifier}"
        return self


def resolve_artifact_reference(corpus, reference: ArtifactReference):  # noqa: C901
    if reference.namespace == "epl":
        return next(
            (
                artifact
                for artifact in corpus.epl.artifacts
                if artifact.id == reference.identifier
            ),
            None,
        )
    if reference.namespace == "external":
        return reference.locator or f"{reference.kind}:{reference.identifier}"
    if reference.namespace != "corpus":
        return None

    if reference.kind == "document":
        return next(
            (
                document
                for document in corpus.documents
                if str(document.id) == str(reference.identifier)
            ),
            None,
        )
    if reference.kind in {"dataframe_column", "dataframe-column"}:
        if corpus.df is not None and reference.identifier in corpus.df.columns:
            return reference.identifier
        return None
    if reference.kind in {"dataframe_row", "dataframe-row"}:
        if corpus.df is None:
            return None
        try:
            return corpus.df.iloc[int(reference.identifier)].to_dict()
        except (IndexError, ValueError, TypeError):
            return None
    if reference.kind == "metadata":
        value = corpus.metadata
        for component in reference.identifier.split("."):
            if isinstance(value, dict) and component in value:
                value = value[component]
            elif isinstance(value, list):
                try:
                    value = value[int(component)]
                except (IndexError, ValueError):
                    return None
            else:
                return None
        return value
    if reference.kind == "relationship":
        relationships = corpus.metadata.get("relationships", [])
        if isinstance(relationships, list):
            return (
                reference.identifier
                if reference.identifier
                in {
                    value
                    for relationship in relationships
                    if isinstance(relationship, dict)
                    for value in (relationship.get("first"), relationship.get("second"))
                    if isinstance(value, str)
                }
                else None
            )
    return None


def parse_artifact_reference(value: str) -> ArtifactReference:
    parts = value.split(":", 2)
    if len(parts) != 3 or not all(parts):
        raise ValueError(  # noqa: TRY003
            f"Invalid artifact reference '{value}'; expected namespace:kind:identifier"
        )
    namespace, kind, identifier = parts
    return ArtifactReference(
        namespace=namespace,
        kind=kind,
        identifier=identifier,
        locator=value,
    )
