from datetime import UTC, datetime
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from .models import JointDisplay, JointDisplayMaterialization, JointDisplayStreamResult


class JointDisplayResult(BaseModel):
    display_id: str
    values: dict = Field(default_factory=dict)
    streams: list[JointDisplayStreamResult] = Field(default_factory=list)
    status: Literal["complete", "partial", "unresolved", "stale"] = "unresolved"
    materialized_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    unresolved: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    human_summary: dict = Field(default_factory=dict)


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
        streams = []
        unresolved = []
        warnings = []

        for stream in display.evidence_streams:
            stream_type = stream.type
            selector = stream.selector
            stream_id = stream.stream_id or f"{stream_type}:{selector}"
            label = stream.label or selector.replace("_", " ").title()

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
                    reason = f"document:{selector}"
                    unresolved.append(reason)
                    streams.append(
                        JointDisplayStreamResult(
                            stream_id=stream_id,
                            label=label,
                            type=stream_type,
                            selector=selector,
                            status="unresolved",
                            unresolved_reason=reason,
                        )
                    )
                else:
                    value = document.text
                    values["document"] = value
                    values[stream_id] = value
                    streams.append(
                        JointDisplayStreamResult(
                            stream_id=stream_id,
                            label=label,
                            type=stream_type,
                            selector=selector,
                            status="resolved",
                            value=value,
                            records=[{"record_id": str(document.id), "value": value}],
                            summary={"document_count": 1},
                        )
                    )

            elif stream_type == "dataframe_column":
                if self.corpus.df is None or selector not in self.corpus.df.columns:
                    reason = f"dataframe_column:{selector}"
                    unresolved.append(reason)
                    streams.append(
                        JointDisplayStreamResult(
                            stream_id=stream_id,
                            label=label,
                            type=stream_type,
                            selector=selector,
                            status="unresolved",
                            unresolved_reason=reason,
                        )
                    )
                else:
                    series = self.corpus.df[selector]
                    records = [
                        {
                            "record_id": str(row_id),
                            "value": None if pd.isna(value) else value,
                        }
                        for row_id, value in series.items()
                    ]
                    raw_values = [record["value"] for record in records]
                    valid_values = [value for value in raw_values if value is not None]
                    summary = {
                        "record_count": len(records),
                        "valid_count": len(valid_values),
                        "null_count": len(records) - len(valid_values),
                    }
                    numeric_values = [
                        value
                        for value in valid_values
                        if isinstance(value, (int, float))
                    ]
                    if numeric_values:
                        summary.update(
                            {
                                "min": min(numeric_values),
                                "max": max(numeric_values),
                                "mean": sum(numeric_values) / len(numeric_values),
                            }
                        )
                    values["dataframe_column"] = raw_values
                    values[stream_id] = raw_values
                    streams.append(
                        JointDisplayStreamResult(
                            stream_id=stream_id,
                            label=label,
                            type=stream_type,
                            selector=selector,
                            status="resolved",
                            value=None,
                            records=records[:10],
                            summary={**summary, "preview_limit": 10},
                        )
                    )

            elif stream_type == "dataframe_row":
                if self.corpus.df is None:
                    reason = f"dataframe_row:{selector}"
                    unresolved.append(reason)
                    streams.append(
                        JointDisplayStreamResult(
                            stream_id=stream_id,
                            label=label,
                            type=stream_type,
                            selector=selector,
                            status="unresolved",
                            unresolved_reason=reason,
                        )
                    )
                else:
                    try:
                        position = int(selector)
                        row = self.corpus.df.iloc[position]
                        value = row.to_dict()
                        row_id = str(self.corpus.df.index[position])
                        values["dataframe_row"] = value
                        values[stream_id] = value
                        streams.append(
                            JointDisplayStreamResult(
                                stream_id=stream_id,
                                label=label,
                                type=stream_type,
                                selector=selector,
                                status="resolved",
                                value=value,
                                records=[{"record_id": row_id, "value": value}],
                                summary={
                                    "record_count": 1,
                                    "null_count": sum(pd.isna(row)),
                                },
                            )
                        )
                    except (IndexError, ValueError, TypeError):
                        reason = f"dataframe_row:{selector}"
                        unresolved.append(reason)
                        streams.append(
                            JointDisplayStreamResult(
                                stream_id=stream_id,
                                label=label,
                                type=stream_type,
                                selector=selector,
                                status="unresolved",
                                unresolved_reason=reason,
                            )
                        )

            elif stream_type == "document_metadata":
                document = next(
                    (
                        item
                        for item in self.corpus.documents
                        if str(item.id) == selector.split(".", 1)[0]
                    ),
                    None,
                )
                field_name = selector.split(".", 1)[1] if "." in selector else ""
                if (
                    document is None
                    or not field_name
                    or field_name not in document.metadata
                ):
                    reason = f"document_metadata:{selector}"
                    unresolved.append(reason)
                    streams.append(
                        JointDisplayStreamResult(
                            stream_id=stream_id,
                            label=label,
                            type=stream_type,
                            selector=selector,
                            status="unresolved",
                            unresolved_reason=reason,
                        )
                    )
                else:
                    value = document.metadata[field_name]
                    values[stream_id] = value
                    streams.append(
                        JointDisplayStreamResult(
                            stream_id=stream_id,
                            label=label,
                            type=stream_type,
                            selector=selector,
                            status="resolved",
                            value=value,
                            records=[{"record_id": str(document.id), "value": value}],
                        )
                    )

            elif stream_type == "saved_query":
                saved = self.corpus.metadata.get("saved_queries", {})
                value = saved.get(selector) if isinstance(saved, dict) else None
                if value is None:
                    reason = f"saved_query:{selector}"
                    unresolved.append(reason)
                    streams.append(
                        JointDisplayStreamResult(
                            stream_id=stream_id,
                            label=label,
                            type=stream_type,
                            selector=selector,
                            status="unresolved",
                            unresolved_reason=reason,
                        )
                    )
                else:
                    values[stream_id] = value
                    streams.append(
                        JointDisplayStreamResult(
                            stream_id=stream_id,
                            label=label,
                            type=stream_type,
                            selector=selector,
                            status="resolved",
                            value=value,
                        )
                    )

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
                    values[stream_id] = value
                    streams.append(
                        JointDisplayStreamResult(
                            stream_id=stream_id,
                            label=label,
                            type=stream_type,
                            selector=selector,
                            status="resolved",
                            value=value,
                        )
                    )
                else:
                    reason = f"corpus_metadata:{selector}"
                    unresolved.append(reason)
                    streams.append(
                        JointDisplayStreamResult(
                            stream_id=stream_id,
                            label=label,
                            type=stream_type,
                            selector=selector,
                            status="unresolved",
                            unresolved_reason=reason,
                        )
                    )

            elif stream_type == "epl_artifact":
                artifact = next(
                    (item for item in self.corpus.epl.artifacts if item.id == selector),
                    None,
                )
                if artifact is None:
                    reason = f"epl_artifact:{selector}"
                    unresolved.append(reason)
                    streams.append(
                        JointDisplayStreamResult(
                            stream_id=stream_id,
                            label=label,
                            type=stream_type,
                            selector=selector,
                            status="unresolved",
                            unresolved_reason=reason,
                        )
                    )
                else:
                    value = artifact.model_dump(mode="json")
                    values["epl_artifact"] = value
                    values[stream_id] = value
                    streams.append(
                        JointDisplayStreamResult(
                            stream_id=stream_id,
                            label=label,
                            type=stream_type,
                            selector=selector,
                            status="resolved",
                            value=value,
                        )
                    )

            else:
                reason = f"unsupported:{stream_type}:{selector}"
                unresolved.append(reason)
                warnings.append("Unsupported joint-display stream type was ignored")
                streams.append(
                    JointDisplayStreamResult(
                        stream_id=stream_id,
                        label=label,
                        type=stream_type,
                        selector=selector,
                        status="unsupported",
                        unresolved_reason=reason,
                    )
                )

        if unresolved:
            warnings.append("One or more evidence streams could not be resolved")

        resolved_count = sum(stream.status == "resolved" for stream in streams)
        status = (
            "complete"
            if resolved_count == len(streams) and streams
            else "partial" if resolved_count else "unresolved"
        )
        materialized_at = datetime.now(UTC)
        human_summary = {
            "title": display.title,
            "question": display.question,
            "unit_of_analysis": display.unit_of_analysis,
            "linkage": display.linkage,
            "integration_status": display.integration_status,
            "stream_summaries": [
                {
                    "stream_id": stream.stream_id,
                    "label": stream.label,
                    "status": stream.status,
                    "summary": stream.summary,
                }
                for stream in streams
            ],
            "limitations": (
                [
                    "Raw values are omitted from the typed snapshot; use source references for full extraction.",
                    "Numeric and qualitative streams require declared linkage before causal or cross-record interpretation.",
                ]
                if unresolved or status != "complete"
                else [
                    "Review the source-linked summaries and aggregate assumptions before interpretation.",
                ]
            ),
        }
        snapshot = JointDisplayMaterialization(
            display_id=display_id,
            status=status,
            materialized_at=materialized_at,
            stream_count=len(streams),
            resolved_count=resolved_count,
            unresolved_count=len(streams) - resolved_count,
            streams=streams,
            human_summary=human_summary,
            integration_status=display.integration_status,
            unresolved=unresolved,
            warnings=warnings,
        )
        display.materialization_result = snapshot
        return JointDisplayResult(
            display_id=display_id,
            values=values,
            streams=streams,
            status=status,
            materialized_at=materialized_at,
            unresolved=unresolved,
            warnings=warnings,
            human_summary=human_summary,
        )
