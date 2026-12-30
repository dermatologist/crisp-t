from pydantic import BaseModel, Field

from .models import JointDisplay


class JointDisplayResult(BaseModel):
    display_id: str
    values: dict = Field(default_factory=dict)
    unresolved: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class JointDisplayService:
    def __init__(self, corpus):
        self.corpus = corpus

    def materialize(self, display_id: str) -> JointDisplayResult:  # noqa: C901
        display = next(
            (
                artifact
                for artifact in self.corpus.epl.artifacts
                if artifact.id == display_id and isinstance(artifact, JointDisplay)
            ),
            None,
        )
        if display is None:
            raise KeyError(f"Unknown joint display: {display_id}")  # noqa: TRY003

        values = {}
        unresolved = []
        warnings = []

        for stream in display.evidence_streams:
            stream_type = stream.get("type")
            selector = stream.get("selector")
            if not isinstance(selector, str):
                unresolved.append(str(stream))
                continue

            if stream_type == "document":
                document = next(
                    (
                        item
                        for item in self.corpus.documents
                        if str(item.id) == selector
                    ),
                    None,
                )
                if document is None:
                    unresolved.append(f"document:{selector}")
                else:
                    values["document"] = document.text

            elif stream_type == "dataframe_column":
                if self.corpus.df is None or selector not in self.corpus.df.columns:
                    unresolved.append(f"dataframe_column:{selector}")
                else:
                    values["dataframe_column"] = (
                        self.corpus.df[selector].dropna().tolist()
                    )

            elif stream_type == "dataframe_row":
                if self.corpus.df is None:
                    unresolved.append(f"dataframe_row:{selector}")
                else:
                    try:
                        values["dataframe_row"] = self.corpus.df.iloc[
                            int(selector)
                        ].to_dict()
                    except (IndexError, ValueError, TypeError):
                        unresolved.append(f"dataframe_row:{selector}")

            elif stream_type == "corpus_metadata":
                value = self.corpus.metadata
                resolved = True
                for component in selector.split("."):
                    if isinstance(value, dict) and component in value:
                        value = value[component]
                    elif isinstance(value, list):
                        try:
                            value = value[int(component)]
                        except (IndexError, ValueError):
                            resolved = False
                            break
                    else:
                        resolved = False
                        break
                if resolved:
                    values["corpus_metadata"] = value
                else:
                    unresolved.append(f"corpus_metadata:{selector}")

            elif stream_type == "epl_artifact":
                artifact = next(
                    (item for item in self.corpus.epl.artifacts if item.id == selector),
                    None,
                )
                if artifact is None:
                    unresolved.append(f"epl_artifact:{selector}")
                else:
                    values["epl_artifact"] = artifact.model_dump(mode="json")

            else:
                unresolved.append(f"unsupported:{stream_type}:{selector}")
                warnings.append(
                    "Arbitrary expressions and unsupported stream types were ignored"
                )

        if unresolved:
            warnings.append("One or more evidence selectors could not be resolved")

        display.materialization_result = {
            "values": values,
            "unresolved": unresolved,
            "warnings": warnings,
        }
        return JointDisplayResult(
            display_id=display_id,
            values=values,
            unresolved=unresolved,
            warnings=warnings,
        )
