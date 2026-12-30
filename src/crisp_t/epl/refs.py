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
