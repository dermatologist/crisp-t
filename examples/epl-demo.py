#!/usr/bin/env python3
"""End-to-end CRISP-T EPL demonstration using the seaborn ``tips`` dataset.

The demo shows how to turn ordinary text and numeric analysis into an auditable
epistemic reasoning record: evidence, assumptions, propositions, inferences,
alternatives, joint displays, confidence, human decisions, theory paths,
lineage, YAML, graph exports, migration, and corpus persistence.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import pandas as pd
import requests
from ruamel.yaml import YAML

from crisp_t.epl import (
    Actor,
    ActorKind,
    AgentAction,
    AlternativeExplanation,
    ArtifactReference,
    ArtifactStatus,
    Assumption,
    ConfidenceService,
    Construct,
    DecisionService,
    EplGraph,
    EplRegistry,
    EplValidator,
    EvidenceBundle,
    EvidenceQuality,
    FeedbackMonitor,
    Inference,
    JointDisplay,
    JointDisplayService,
    LegacyMigrator,
    LineageQuery,
    LinkType,
    Proposition,
    ProvenanceRecord,
    TheoryPath,
    YamlProjectSerializer,
    artifact_representation,
)
from crisp_t.model import Corpus, Document
from crisp_t.read_data import ReadData

DEFAULT_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/tips.csv"


def section(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def human_actor(actor_id: str = "researcher-001") -> Actor:
    return Actor(id=actor_id, kind=ActorKind.HUMAN, name="Demo Researcher")


def provenance(
    actor: Actor, method: str, references: list[ArtifactReference] | None = None
) -> ProvenanceRecord:
    """Create a provenance record with explicit actor and extraction method."""
    return ProvenanceRecord(
        created_by=actor,
        source_artifacts=references or [],
        extraction_method=method,
    )


def print_json(label: str, payload) -> None:
    print(f"{label}: {json.dumps(payload, indent=2, default=str)}")


def load_tips(url: str, out_dir: Path) -> tuple[pd.DataFrame, Corpus]:
    section("1. Download and inspect the tips dataset")
    print("This demo downloads directly from:")
    print(f"  {url}")

    response = requests.get(url, timeout=30)
    response.raise_for_status()
    tips = pd.read_csv(io.StringIO(response.text))
    tips["tip_pct"] = tips["tip"] / tips["total_bill"] * 100.0
    out_dir.mkdir(parents=True, exist_ok=True)
    tips.to_csv(out_dir / "tips.csv", index=False)

    print(f"Downloaded {len(tips)} observations and {len(tips.columns)} columns.")
    print("Columns:", ", ".join(tips.columns))
    print("Mean tip percentage:", round(float(tips["tip_pct"].mean()), 2))
    print("Mean total bill:", round(float(tips["total_bill"].mean()), 2))

    # Source-linked text summaries provide one stable document reference per row.
    documents = []
    for index in range(12):
        row = tips.iloc[index]
        doc_id = f"tip-{index:03d}"
        documents.append(
            Document(
                id=doc_id,
                name=f"Tips observation {index}",
                description="Source-linked tips dataset observation",
                score=0.0,
                timestamp=None,
                text=(
                    f"A {row['sex']} {row['smoker']} smoker status was recorded "
                    f"during {row['time']} on {row['day']}. Party size was {row['size']}; "
                    f"the bill was {row['total_bill']:.2f}, tip was {row['tip']:.2f}, "
                    f"and tip percentage was {row['tip_pct']:.2f}."
                ),
                metadata={
                    "source_row": int(index),
                    "day": row["day"],
                    "time": row["time"],
                    "smoker": row["smoker"],
                    "sex": row["sex"],
                    "party_size": int(row["size"]),
                },
            )
        )

    corpus = Corpus(
        id="tips-epl-demo",
        score=0.0,
        name="Seaborn tips EPL demo",
        description="Mixed-data evidence and theory demonstration using the tips dataset.",
        documents=documents,
        df=tips,
        metadata={
            "dataset": "mwaskom/seaborn-data/tips.csv",
            "source_url": url,
            "integration_goal": "Compare party size, day, and smoking context with tipping behavior.",
        },
    )

    # Preserve the existing analytical relationship format as it is in v2.
    corpus.add_relationship(
        "text:party-size",
        "num:size",
        "correlates",
    )

    print("Created Corpus with:")
    print(f"  {len(corpus.documents)} source-linked text summaries")
    print(f"  {len(tips)} numeric/DataFrame rows")
    print("  1 legacy relationship preserved in corpus.metadata")
    return tips, corpus


def migration_demo(corpus: Corpus) -> None:
    section("2. Preview and apply legacy migration")
    print("Legacy migration is opt-in and copy-producing.")
    print(
        "It creates source candidates for documents, metadata, and relationships, but it does not interpret topics, clusters, or numeric results as findings."
    )
    print(
        "DataFrame rows and columns remain unmigrated unless an explicit DataFrame scope is selected."
    )

    migrator = LegacyMigrator(
        corpus,
        include_documents=True,
        include_metadata=True,
        include_relationships=True,
    )
    preview = migrator.preview()
    print_json("Migration preview", preview.model_dump(mode="json"))

    result = migrator.apply()
    print_json("Migration applied", result.model_dump(mode="json"))
    print("Legacy metadata and relationships were left unchanged:")
    print_json("Legacy relationship", corpus.metadata["relationships"])


def build_epistemic_state(corpus: Corpus) -> dict[str, str]:
    section(
        "3. Create assumptions, constructs, evidence, propositions, and an inference"
    )

    actor = human_actor()
    tool_actor = Actor(
        id="pandas-demo", kind=ActorKind.TOOL, name="Pandas Demo", version="1.0"
    )
    registry = EplRegistry(corpus)

    assumption = registry.create(
        Assumption,
        "Independent observations",
        "The observations are treated as independent for this exploratory example.",
        responsible_party=actor.id,
        provenance=provenance(actor, "research-design-assumption"),
        statement="Each tips row represents an independent dining observation.",
        rationale="The dataset does not provide a participant or party identifier.",
        validation_criteria=[
            "Verify repeated party or waiter IDs in an extended dataset"
        ],
    )

    construct = registry.create(
        Construct,
        "Tip percentage",
        "A normalized measure of gratuity relative to bill amount.",
        responsible_party=actor.id,
        provenance=provenance(tool_actor, "pandas-transformation"),
        definition="tip divided by total_bill, multiplied by 100.",
        indicators=["tip_pct", "tip", "total_bill"],
    )

    tips_df = corpus.df
    if tips_df is None:
        raise RuntimeError("The demo requires a numeric DataFrame")  # noqa: TRY003

    evidence_quant = registry.create(
        EvidenceBundle,
        "Numeric tipping evidence",
        "Descriptive evidence for bill, party size, tip, and tip percentage.",
        responsible_party=actor.id,
        provenance=provenance(
            tool_actor,
            "pandas-descriptive-statistics",
            [
                ArtifactReference(
                    namespace="corpus", kind="dataframe-column", identifier="tip_pct"
                ),
                ArtifactReference(
                    namespace="corpus", kind="dataframe-column", identifier="size"
                ),
                ArtifactReference(
                    namespace="corpus", kind="dataframe-column", identifier="total_bill"
                ),
            ],
        ),
        references=[
            ArtifactReference(
                namespace="corpus", kind="dataframe-column", identifier="tip_pct"
            ),
            ArtifactReference(
                namespace="corpus", kind="dataframe-column", identifier="size"
            ),
            ArtifactReference(
                namespace="corpus", kind="dataframe-column", identifier="total_bill"
            ),
        ],
        inclusion_rationale="Numeric columns directly relevant to party size and tipping.",
        exclusion_rationale="No causal covariates beyond the source dataset were added.",
        quality_assessments=[
            EvidenceQuality(
                sample_size=len(tips_df),
                methodology_rigor="moderate",
                source_reliability="moderate",
                data_collection_quality="moderate",
                directness="direct",
                bias_notes=[
                    "Public demo data may reflect non-random restaurant observations."
                ],
                reviewed_by=actor.id,
            )
        ],
    )

    evidence_context = registry.create(
        EvidenceBundle,
        "Dining-context evidence",
        "Source-linked summaries of day, time, smoking status, and party size.",
        responsible_party=actor.id,
        provenance=provenance(
            tool_actor,
            "document-summary-extraction",
            [
                ArtifactReference(
                    namespace="corpus", kind="document", identifier="tip-000"
                )
            ],
        ),
        references=[
            ArtifactReference(
                namespace="corpus", kind="document", identifier=f"tip-{index:03d}"
            )
            for index in range(12)
        ],
        inclusion_rationale="The first 12 source summaries provide inspectable dining-context examples.",
        exclusion_rationale="Only a bounded sample is used; this is not a full qualitative coding pass.",
        quality_assessments=[
            EvidenceQuality(
                sample_size=12,
                methodology_rigor="moderate",
                source_reliability="moderate",
                data_collection_quality="moderate",
                directness="supporting",
                bias_notes=[
                    "Synthetic summaries contain no interview interpretation and may omit context."
                ],
                reviewed_by=actor.id,
            )
        ],
    )

    evidence_contradiction = registry.create(
        EvidenceBundle,
        "Smoking-context contradiction evidence",
        "A descriptive bundle for comparing tip percentages by smoker status.",
        responsible_party=actor.id,
        provenance=provenance(
            tool_actor,
            "pandas-groupby",
            [
                ArtifactReference(
                    namespace="corpus", kind="dataframe-column", identifier="smoker"
                ),
                ArtifactReference(
                    namespace="corpus", kind="dataframe-column", identifier="tip_pct"
                ),
            ],
        ),
        references=[
            ArtifactReference(
                namespace="corpus", kind="dataframe-column", identifier="smoker"
            ),
            ArtifactReference(
                namespace="corpus", kind="dataframe-column", identifier="tip_pct"
            ),
        ],
        inclusion_rationale="Smoking status is used as a challenge to party-size interpretation.",
        quality_assessments=[
            EvidenceQuality(
                sample_size=len(tips_df),
                methodology_rigor="moderate",
                source_reliability="moderate",
                data_collection_quality="moderate",
                directness="supporting",
                bias_notes=[
                    "Confounding by day, time, waiter, and party composition is possible."
                ],
                reviewed_by=actor.id,
            )
        ],
    )

    proposition = registry.create(
        Proposition,
        "Party size may predict total tipping behavior",
        "This claim is bounded to descriptive association, not causation.",
        responsible_party=actor.id,
        provenance=provenance(actor, "human-proposition"),
        statement="Party size is associated with total tip amount, while tip percentage is a separate scale-sensitive outcome.",
        scope="Seaborn tips dataset",
        conditions=["Cross-sectional observation", "No causal adjustment"],
    )

    alternative = registry.create(
        AlternativeExplanation,
        "Smoking, day, or time composition explains the pattern",
        "Dining context could confound or replace party-size interpretation.",
        responsible_party=actor.id,
        provenance=provenance(actor, "human-alternative"),
        statement="Differences in smoking status, day, or meal time may explain apparent party-size differences.",
        evidence=[
            ArtifactReference(
                namespace="corpus", kind="dataframe-column", identifier="smoker"
            ),
            ArtifactReference(
                namespace="corpus", kind="dataframe-column", identifier="day"
            ),
        ],
        testing_strategy="Compare adjusted group means and inspect source rows before any causal interpretation.",
    )

    inference = registry.create(
        Inference,
        "Larger parties leave larger total tips",
        "Descriptive evidence supports a total-tip association, with context qualifications.",
        responsible_party=actor.id,
        provenance=provenance(actor, "human-inference"),
        statement="Within this dataset, larger parties tend to have larger total tips; normalized tip percentage should be interpreted separately.",
        supported_by=[evidence_quant.id, evidence_context.id],
        challenged_by=[evidence_contradiction.id],
        alternatives=[alternative.id],
        status=ArtifactStatus.UNDER_REVIEW,
    )

    agent_action = registry.create(
        AgentAction,
        "Computed descriptive evidence",
        "Pandas calculated group means and normalized tip percentages.",
        responsible_party="pandas-demo",
        provenance=provenance(tool_actor, "pandas-agent-action"),
        actor=tool_actor,
        action_type="descriptive_computation",
        inputs={"source_url": corpus.metadata["source_url"]},
        outputs={
            "mean_tip_pct": round(float(tips_df["tip_pct"].mean()), 3),
            "rows": len(tips_df),
        },
        policy_result="proposal_only",
    )

    # All core directed-relationship types are demonstrated below.
    registry.link(evidence_quant.id, inference.id, LinkType.SUPPORTS)
    registry.link(evidence_context.id, inference.id, LinkType.SUPPORTS)
    registry.link(evidence_contradiction.id, inference.id, LinkType.CONTRADICTS)
    registry.link(inference.id, proposition.id, LinkType.DERIVED_FROM)
    registry.link(assumption.id, inference.id, LinkType.DEPENDS_ON)
    registry.link(construct.id, proposition.id, LinkType.REFINES)
    registry.link(inference.id, alternative.id, LinkType.CONSIDERS)

    joint_display = registry.create(
        JointDisplay,
        "Party size and tipping joint display",
        "Compare qualitative row summaries, numeric columns, and EPL context.",
        responsible_party=actor.id,
        provenance=provenance(actor, "joint-display-specification"),
        question="How do party size and dining context relate to tip percentage and total tip?",
        evidence_streams=[
            {"type": "dataframe_column", "selector": "size"},
            {"type": "dataframe_column", "selector": "tip"},
            {"type": "dataframe_column", "selector": "tip_pct"},
            {"type": "dataframe_row", "selector": "0"},
            {"type": "document", "selector": "tip-000"},
            {"type": "corpus_metadata", "selector": "integration_goal"},
        ],
        comparison_dimensions=["party_size", "smoker_status", "day", "time", "tip_pct"],
        desired_output_fields=["source", "comparison", "meta-inference", "unresolved"],
        meta_inference=inference.id,
    )

    registry.link(joint_display.id, inference.id, LinkType.MATERIALIZES)

    theory_path = registry.create(
        TheoryPath,
        "Tipping-context theory path",
        "A proposed path from dining context through evidence to interpretation.",
        responsible_party=actor.id,
        provenance=provenance(actor, "theory-path-proposal"),
        artifact_ids=[
            assumption.id,
            construct.id,
            evidence_quant.id,
            evidence_context.id,
            proposition.id,
            inference.id,
            alternative.id,
            joint_display.id,
        ],
        edge_ids=[
            link.id
            for link in corpus.epl.links
            if link.target in {inference.id, proposition.id, alternative.id}
        ],
        scope="Exploratory mixed-data interpretation, not causal theory",
    )
    registry.link(inference.id, theory_path.id, LinkType.DEPENDS_ON)

    print_json("Assumption", assumption.model_dump(mode="json"))
    print_json("Construct", construct.model_dump(mode="json"))
    print_json("Inference", inference.model_dump(mode="json"))
    print_json("AgentAction", agent_action.model_dump(mode="json"))
    print_json("TheoryPath", theory_path.model_dump(mode="json"))

    return {
        "assumption": assumption.id,
        "construct": construct.id,
        "evidence_quant": evidence_quant.id,
        "evidence_context": evidence_context.id,
        "evidence_contradiction": evidence_contradiction.id,
        "proposition": proposition.id,
        "alternative": alternative.id,
        "inference": inference.id,
        "joint_display": joint_display.id,
        "theory_path": theory_path.id,
    }


def validate_joint_display_and_lineage(corpus: Corpus, ids: dict[str, str]) -> None:
    section("4. Validate evidence, materialize the joint display, and trace lineage")

    validation = EplValidator(corpus).validate()
    print_json(
        "Validation",
        {
            "valid": validation.is_valid,
            "errors": [issue.message for issue in validation.errors],
            "warnings": [issue.message for issue in validation.warnings],
        },
    )

    joint_display = JointDisplayService(corpus).materialize(ids["joint_display"])
    print_json("Joint display materialization", joint_display.model_dump(mode="json"))

    query = LineageQuery(corpus)
    for query_name in (
        "why",
        "evidence",
        "assumptions",
        "contradictions",
        "alternatives",
        "impact",
        "history",
    ):
        result = getattr(query, query_name)(
            ids["inference"] if query_name != "impact" else ids["assumption"]
        )
        print_json(f"Lineage: {query_name}", result.__dict__)


def confidence_and_decisions(corpus: Corpus, ids: dict[str, str]) -> None:
    section("5. Assess confidence and run the human decision boundary")

    confidence = ConfidenceService(corpus)
    actor = human_actor()

    first_assessment = confidence.assess(ids["inference"])
    print_json("Heuristic confidence", first_assessment.model_dump(mode="json"))

    # Demonstrate an explicit manual override. It must retain the AI/heuristic history.
    override = confidence.set_manual(
        ids["inference"],
        actor,
        "The researcher reviewed the source-linked evidence and a plausible confounder.",
        label="high",
        score=0.95,
    )
    print_json("Manual confidence override", override.model_dump(mode="json"))

    warnings = FeedbackMonitor(corpus).monitor()
    print_json(
        "Divergence and feedback monitor warnings",
        [warning.__dict__ for warning in warnings],
    )

    decisions = DecisionService(corpus)

    # Demonstrate that an AI actor cannot approve.
    try:
        decisions.approve(
            ids["inference"],
            requested_action="activate",
            rationale="AI attempted approval",
            actor=Actor(id="ai-demo", kind=ActorKind.AI),
            target_version=corpus.epl.artifacts[
                next(
                    i
                    for i, artifact in enumerate(corpus.epl.artifacts)
                    if artifact.id == ids["inference"]
                )
            ].version,
        )
    except PermissionError as exc:
        print("AI approval blocked:", exc)

    inference = next(
        artifact for artifact in corpus.epl.artifacts if artifact.id == ids["inference"]
    )
    decision = decisions.approve(
        ids["inference"],
        requested_action="activate",
        rationale="Evidence, method limits, and the smoking/day/time alternative were reviewed.",
        actor=actor,
        target_version=inference.version,
        alternatives_considered=[ids["alternative"]],
    )
    print_json("Human decision result", decision.model_dump(mode="json"))


def supersede_deprecate_and_agent_history(corpus: Corpus, ids: dict[str, str]) -> None:
    section("6. Demonstrate supersede and deprecation behavior")

    registry = EplRegistry(corpus)
    superseded = registry.supersede(
        ids["alternative"],
        "Expanded context alternative: dining context and party composition",
        reason="Additional time and smoking context should be explicit",
    )
    print("Superseded alternative:", superseded.id, "version", superseded.version)

    deprecated = registry.deprecate(
        ids["evidence_contradiction"] if False else ids["alternative"],
        reason="Replace by the superseded, more complete alternative; preserve history",
    )
    print("Deprecated alternative:", deprecated.id, "status", deprecated.status.value)


def graph_and_progressive_output(
    corpus: Corpus, ids: dict[str, str], out_dir: Path
) -> None:
    section("7. Progressive disclosure and graph exports")

    for level in ("summary", "detail", "raw"):
        print_json(
            f"Representation: {level}",
            artifact_representation(corpus, ids["inference"], level),
        )

    graph = EplGraph(corpus)
    graph.export_json(out_dir / "tips-epl.json")
    graph.export_graphml(out_dir / "tips-epl.graphml")
    graph.export_gexf(out_dir / "tips-epl.gexf")

    print("Exported EPL graph files:")
    print("  tips-epl.json")
    print("  tips-epl.graphml")
    print("  tips-epl.gexf")


def yaml_demo(corpus: Corpus, out_dir: Path) -> None:
    section("8. Export, inspect, conflict, and import YAML")

    projection = out_dir / "epl-projection"
    report = YamlProjectSerializer(corpus).export_projection(projection)
    print_json("YAML export report", report.model_dump(mode="json"))

    identical = YamlProjectSerializer(corpus).import_projection(projection)
    print_json("Identical YAML import", identical.model_dump(mode="json"))

    inference_file = projection / "epl" / "inferences" / "INF-001.yaml"
    if inference_file.exists():
        yaml = YAML()
        yaml.preserve_quotes = True
        with inference_file.open("r", encoding="utf-8") as stream:
            payload = yaml.load(stream)
        payload["summary"] = "Edited in YAML: larger parties leave larger total tips"
        with inference_file.open("w", encoding="utf-8") as stream:
            yaml.dump(payload, stream)

        blocked = YamlProjectSerializer(corpus).import_projection(projection)
        print_json(
            "Differing YAML import without replacement", blocked.model_dump(mode="json")
        )

        replaced = YamlProjectSerializer(corpus).import_projection(
            projection, allow_replace=True
        )
        print_json(
            "Differing YAML import with explicit replacement",
            replaced.model_dump(mode="json"),
        )


def save_and_reload(corpus: Corpus, out_dir: Path) -> None:
    section("9. Save and reload the complete corpus")

    writer = ReadData(corpus=corpus)
    writer.write_corpus_to_json(str(out_dir), corpus=corpus)

    restored = ReadData().read_corpus_from_json(str(out_dir))
    print("Restored corpus:", restored.id)
    if restored.df is None:
        raise RuntimeError("Restored corpus lost its DataFrame")  # noqa: TRY003
    print("Restored DataFrame rows:", len(restored.df))
    print("Restored DataFrame rows:", len(restored.df))
    print("Restored EPL artifacts:", len(restored.epl.artifacts))
    print("Restored EPL links:", len(restored.epl.links))
    print("Restored audit events:", len(restored.epl.audit_events))

    print("\nSaved corpus files:")
    print("  corpus.json")
    print("  corpus_df.csv")
    print("  tips-epl.json / tips-epl.graphml / tips-epl.gexf")
    print("  epl-projection/")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CRISP-T version 3 EPL end-to-end demo"
    )
    parser.add_argument(
        "--url", default=DEFAULT_URL, help="Directly downloadable tips.csv URL"
    )
    parser.add_argument(
        "--out", default="workspace/epl-tips-demo", help="Output directory"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)

    _tips, corpus = load_tips(args.url, out_dir)
    migration_demo(corpus)
    ids = build_epistemic_state(corpus)
    validate_joint_display_and_lineage(corpus, ids)
    confidence_and_decisions(corpus, ids)
    supersede_deprecate_and_agent_history(corpus, ids)
    graph_and_progressive_output(corpus, ids, out_dir)
    yaml_demo(corpus, out_dir)
    save_and_reload(corpus, out_dir)

    section("Complete EPL demo")
    print("The tips corpus now contains typed evidence, inference, alternatives,")
    print("confidence history, an audit trail, a human decision, lineage, theory path,")
    print("YAML projection, graph exports, and saved corpus JSON/CSV.")


if __name__ == "__main__":
    main()
