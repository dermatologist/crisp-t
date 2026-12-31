#!/usr/bin/env python3
"""Extended CRISP-T triangulation demo using real text and numeric analyses.

This script performs available CRISP-T text and numeric analysis methods on the
seaborn ``tips`` dataset, then converts those outputs into source-linked EPL
artifacts and demonstrates a complete evidence-to-theory workflow.

The data is downloaded directly from:
https://raw.githubusercontent.com/mwaskom/seaborn-data/master/tips.csv
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import pandas as pd
import requests

from crisp_t.cluster import Cluster
from crisp_t.csv import Csv
from crisp_t.epl import (
    Actor,
    ActorKind,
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
from crisp_t.ml import ML
from crisp_t.model import Corpus, Document
from crisp_t.read_data import ReadData
from crisp_t.sentiment import Sentiment

DEFAULT_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/tips.csv"


def section(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def human_actor() -> Actor:
    return Actor(id="researcher-001", kind=ActorKind.HUMAN, name="Researcher")


def tool_actor(tool_id: str, name: str) -> Actor:
    return Actor(id=tool_id, kind=ActorKind.TOOL, name=name, version="repo-version")


def provenance(
    actor: Actor, method: str, references: list[ArtifactReference] | None = None
) -> ProvenanceRecord:
    return ProvenanceRecord(
        created_by=actor,
        source_artifacts=references or [],
        extraction_method=method,
    )


def print_json(label: str, payload) -> None:
    print(f"{label}: {json.dumps(payload, indent=2, default=str)}")


def download_tips(url: str, out_dir: Path) -> pd.DataFrame:
    section("1. Download and inspect tips.csv")
    print("Direct data source:", url)

    response = requests.get(url, timeout=30)
    response.raise_for_status()
    tips = pd.read_csv(io.StringIO(response.text))

    tips["id"] = [f"tip-{index:03d}" for index in range(len(tips))]
    tips["tip_pct"] = tips["tip"] / tips["total_bill"] * 100.0
    tips["high_tip"] = (tips["tip_pct"] >= tips["tip_pct"].median()).astype(int)

    out_dir.mkdir(parents=True, exist_ok=True)
    tips.to_csv(out_dir / "tips.csv", index=False)

    print(f"Rows: {len(tips)}")
    print("Columns:", ", ".join(tips.columns))
    print("Median tip percentage:", round(float(tips["tip_pct"].median()), 2))
    print("High-tip rows:", int(tips["high_tip"].sum()))
    print("Low-tip rows:", int((tips["high_tip"] == 0).sum()))
    return tips


def create_corpus(tips: pd.DataFrame, url: str) -> Corpus:
    section("2. Build a source-linked text and numeric corpus")

    documents = []
    for row_index in range(len(tips)):
        row = tips.iloc[row_index]
        doc_id = f"tip-{row_index:03d}"
        documents.append(
            Document(
                id=doc_id,
                name=f"Tips row {row_index}",
                description="Source-linked mixed-data observation",
                score=0.0,
                timestamp=None,
                text=(
                    f"A party of {row['size']} had a {row['total_bill']:.2f} bill "
                    f"on {row['day']} during {row['time']}. The tip was {row['tip']:.2f}, "
                    f"which is {row['tip_pct']:.2f} percent. Smoker status is {row['smoker']} "
                    f"and sex is {row['sex']}."
                ),
                metadata={
                    "source_row": row_index,
                    "day": row["day"],
                    "time": row["time"],
                    "smoker": row["smoker"],
                    "sex": row["sex"],
                    "party_size": int(row["size"]),
                    "tip_pct": float(row["tip_pct"]),
                    "high_tip": int(row["high_tip"]),
                },
            )
        )

    numeric_df = pd.DataFrame(
        {
            "id": tips["id"],
            "total_bill": tips["total_bill"],
            "tip": tips["tip"],
            "size": tips["size"],
            "tip_pct": tips["tip_pct"],
            "high_tip": tips["high_tip"],
            "smoker_yes": (tips["smoker"] == "Yes").astype(int),
            "time_lunch": (tips["time"] == "Lunch").astype(int),
            "day_sat": (tips["day"] == "Sat").astype(int),
            "day_sun": (tips["day"] == "Sun").astype(int),
            "day_thur": (tips["day"] == "Thur").astype(int),
        }
    )

    corpus = Corpus(
        id="tips-epl-extended",
        name="Seaborn tips extended triangulation",
        description="Real text and numeric analysis feeding an EPL reasoning record",
        score=0.0,
        documents=documents,
        df=numeric_df,
        metadata={
            "dataset": "mwaskom/seaborn-data/tips.csv",
            "source_url": url,
            "integration_goal": "Triangulate dining context, numeric tipping behavior, text sentiment, topic structure, and inferred party-size effects.",
        },
    )
    corpus.add_relationship(
        "text:party-size",
        "num:size",
        "correlates",
    )

    print(
        "Created Corpus:",
        len(corpus.documents),
        "documents,",
        len(numeric_df),
        "numeric rows",
    )
    print("Existing legacy relationship:", corpus.metadata["relationships"])
    return corpus


def run_text_analysis(corpus: Corpus) -> dict:
    section("3. Run CRISP-T text analysis")

    # The Text cache key for Sentiment is corpus-wide. Remove it so this corpus's
    # 244 source-linked summaries are never replaced by another cached corpus.
    cache_file = Path("cache") / "spacy_docs_corpus.pkl"
    if cache_file.exists():
        cache_file.unlink()

    sentiment = Sentiment(corpus)
    sentiment_result = sentiment.get_sentiment(documents=True, verbose=False)

    compound_scores = {}
    for doc in corpus.documents:
        scores = sentiment_result.get(str(doc.id))
        if isinstance(scores, dict):
            compound = float(scores.get("compound", 0.0))
            doc.metadata["sentiment_score"] = compound
            doc.metadata["high_sentiment"] = int(compound >= 0.05)
            compound_scores[doc.id] = compound

    mean_compound = sum(compound_scores.values()) / len(compound_scores)
    positive_count = sum(score > 0.05 for score in compound_scores.values())
    negative_count = sum(score < -0.05 for score in compound_scores.values())

    print("VADER document sentiment completed:")
    print("  Mean compound:", round(mean_compound, 4))
    print("  Positive:", positive_count)
    print("  Negative:", negative_count)

    cluster = Cluster(corpus)
    cluster.build_lda_model(topics=3)
    print("LDA topic output:")
    cluster.print_topics(num_words=6)
    print("LDA cluster assignments and quality:")
    clusters = cluster.print_clusters(verbose=False)

    return {
        "mean_compound": mean_compound,
        "positive_count": positive_count,
        "negative_count": negative_count,
        "lda_clusters": clusters,
        "topics_metadata": corpus.metadata.get("topics", ""),
        "coherence": corpus.metadata.get("coherence_score"),
        "perplexity": corpus.metadata.get("perplexity"),
    }


def run_numeric_analysis(corpus: Corpus) -> dict:
    section("4. Run CRISP-T numeric and cross-modal analysis")

    cross_df = corpus.df.copy() if corpus.df is not None else pd.DataFrame()

    csv = Csv(corpus=corpus)

    # Numeric-only feature view for reliable clustering and regression.
    feature_df = corpus.df.copy() if corpus.df is not None else pd.DataFrame()
    feature_df = feature_df[
        [
            "total_bill",
            "tip",
            "size",
            "tip_pct",
            "smoker_yes",
            "time_lunch",
            "day_sat",
            "day_sun",
            "day_thur",
            "high_tip",
        ]
    ]
    csv.df = feature_df

    ml = ML(csv)

    kmeans_result = ml.get_kmeans(number_of_clusters=3, seed=42, verbose=False)
    numeric_clusters = kmeans_result[1]
    print("KMeans completed:", [len(members) for members in numeric_clusters])

    regression = ml.get_regression("tip_pct", mcp=False)
    print_json("Numeric regression for tip_pct", regression)

    decision_tree = ml.decision_tree_classifier(
        y="high_tip",
        top_n=5,
        test_size=0.5,
        random_state=1,
        max_depth=4,
    )

    if isinstance(decision_tree, tuple):
        confusion_matrix, importances, tree_rules, trained_model = decision_tree
        feature_names = [
            "total_bill",
            "tip",
            "size",
            "tip_pct",
            "smoker_yes",
            "time_lunch",
            "day_sat",
            "day_sun",
            "day_thur",
        ]
        if hasattr(trained_model, "feature_importances_"):
            ranked = sorted(
                zip(feature_names, trained_model.feature_importances_, strict=False),
                key=lambda item: item[1],
                reverse=True,
            )
        else:
            ranked = []
    else:
        confusion_matrix = None
        importances = None
        tree_rules = str(decision_tree)
        ranked = []

    print("Top decision-tree features:")
    for name, score in ranked[:5]:
        print(f"  {name}: {score:.4f}")

    # Cross-modal linkage: text sentiment metadata linked to DataFrame row IDs.
    csv_cross = Csv(corpus=corpus)
    csv_cross.df = cross_df
    ml_cross = ML(csv_cross)

    sentiment_regression = ml_cross.get_regression(
        y="high_sentiment",
        mcp=False,
        linkage_method="id",
        aggregation="majority",
    )

    print_json("Text-to-numeric sentiment linkage regression", sentiment_regression)

    return {
        "kmeans_members": numeric_clusters,
        "numeric_regression": regression,
        "decision_tree_confusion_matrix": confusion_matrix,
        "decision_tree_importances": importances,
        "decision_tree_rules": tree_rules,
        "decision_tree_ranked": ranked,
        "sentiment_regression": sentiment_regression,
    }


def migration_preview(corpus: Corpus) -> None:
    section("5. Preview and apply legacy migration")

    migrator = LegacyMigrator(corpus)
    preview = migrator.preview()
    print_json("Migration preview", preview.model_dump(mode="json"))

    result = migrator.apply()
    print_json("Migration applied", result.model_dump(mode="json"))
    print(
        "Legacy metadata and relationships remain unchanged because no migration scope was selected."
    )
    print(
        "Migration candidates are opt-in; documents, metadata, relationships, and DataFrame objects are not migrated by default."
    )


def build_epl(
    corpus: Corpus, text_analysis: dict, numeric_analysis: dict
) -> dict[str, str]:
    section("6. Convert computational outputs into EPL evidence and theory")

    actor = human_actor()
    ai_actor = tool_actor("crisp-analysis", "CRISP-T analysis pipeline")
    registry = EplRegistry(corpus)

    assumption = registry.create(
        Assumption,
        "Exploratory independence",
        "Observations are treated independently for this demonstration.",
        responsible_party=actor.id,
        provenance=provenance(actor, "research-design-assumption"),
        statement="Each tips row is an independent observational unit.",
        rationale="The public dataset does not identify repeat parties or waiters.",
        validation_criteria=[
            "Verify repeated party identifiers in a production dataset"
        ],
    )

    construct = registry.create(
        Construct,
        "Dining-context tipping",
        "A mixed-data construct combining party, bill, tip, sentiment, and context.",
        responsible_party=actor.id,
        provenance=provenance(actor, "human-construct"),
        definition="Tipping behavior interpreted in relation to party size and dining context.",
        indicators=["tip_pct", "size", "smoker", "day", "time", "sentiment_score"],
    )

    numeric_evidence = registry.create(
        EvidenceBundle,
        "Numeric tipping analysis",
        "CRISP-T numeric clustering and regression evidence.",
        responsible_party=actor.id,
        provenance=provenance(
            ai_actor,
            "crisp-csv-ml-analysis",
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
        inclusion_rationale="Numeric evidence directly relevant to party size and tip percentage.",
        exclusion_rationale="No causal adjustment or repeated-measures design was available.",
        quality_assessments=[
            EvidenceQuality(
                sample_size=len(corpus.df) if corpus.df is not None else None,
                methodology_rigor="moderate",
                source_reliability="moderate",
                data_collection_quality="moderate",
                directness="direct",
                bias_notes=[
                    "Observational data",
                    "No participant repeat identifier",
                    "Potential confounding",
                ],
                reviewed_by=actor.id,
            )
        ],
    )

    text_evidence = registry.create(
        EvidenceBundle,
        "Text-derived sentiment and topic evidence",
        "CRISP-T Sentiment and Cluster outputs are evidence candidates.",
        responsible_party=actor.id,
        provenance=provenance(
            ai_actor,
            "crisp-sentiment-and-lda",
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
            for index in range(len(corpus.documents))
        ],
        inclusion_rationale="All source-linked tips summaries were analyzed by VADER and LDA.",
        exclusion_rationale="The summaries are generated descriptions, not researcher-coded qualitative interview accounts.",
        quality_assessments=[
            EvidenceQuality(
                sample_size=len(corpus.documents),
                methodology_rigor="low",
                source_reliability="moderate",
                data_collection_quality="moderate",
                directness="supporting",
                bias_notes=[
                    "Synthetic source summaries",
                    "LDA coherence can be unstable",
                    "VADER treats short summaries",
                ],
                reviewed_by=actor.id,
            )
        ],
    )

    cross_modal_evidence = registry.create(
        EvidenceBundle,
        "Text-to-numeric sentiment linkage evidence",
        "Regression linking source-linked text sentiment to numeric dining attributes.",
        responsible_party=actor.id,
        provenance=provenance(
            ai_actor,
            "crisp-cross-modal-regression",
            [
                ArtifactReference(
                    namespace="corpus",
                    kind="dataframe-column",
                    identifier="sentiment_score",
                )
            ],
        ),
        references=[
            ArtifactReference(
                namespace="corpus", kind="document", identifier=f"tip-{index:03d}"
            )
            for index in range(len(corpus.documents))
        ]
        + [
            ArtifactReference(
                namespace="corpus", kind="dataframe-column", identifier="total_bill"
            ),
            ArtifactReference(
                namespace="corpus", kind="dataframe-column", identifier="tip_pct"
            ),
        ],
        inclusion_rationale="Text sentiment was linked to matching numeric rows by stable document/row ID.",
        exclusion_rationale="Sentiment is not an interview code and should not receive interpretive authority by itself.",
        quality_assessments=[
            EvidenceQuality(
                sample_size=len(corpus.documents),
                methodology_rigor="moderate",
                source_reliability="moderate",
                data_collection_quality="moderate",
                directness="supporting",
                bias_notes=[
                    "One-row linkage",
                    "No external validation",
                    "Potential sentiment/summary artifact",
                ],
                reviewed_by=actor.id,
            )
        ],
    )

    contradiction = registry.create(
        AlternativeExplanation,
        "Context composition alternative",
        "Time, day, smoking status, or party composition may explain the apparent pattern.",
        responsible_party=actor.id,
        provenance=provenance(actor, "human-alternative"),
        statement="Dining context variables may confound or replace party-size effects.",
        evidence=[
            ArtifactReference(
                namespace="corpus", kind="dataframe-column", identifier="smoker_yes"
            ),
            ArtifactReference(
                namespace="corpus", kind="dataframe-column", identifier="time_lunch"
            ),
            ArtifactReference(
                namespace="corpus", kind="dataframe-column", identifier="day_sat"
            ),
        ],
        testing_strategy="Compare adjusted means, clusters, and source rows across context groups.",
    )

    proposition = registry.create(
        Proposition,
        "Party size and context jointly qualify tipping",
        "A bounded mixed-data proposition for the exploratory tips dataset.",
        responsible_party=actor.id,
        provenance=provenance(actor, "human-proposition"),
        statement="Party size is associated with total tipping and normalized tip percentage, while dining context and text sentiment qualify the result.",
        scope="Seaborn tips dataset; observational exploratory analysis",
        conditions=[
            "No causal adjustment",
            "No repeat-party inference",
            "No validated qualitative coding",
        ],
    )

    inference = registry.create(
        Inference,
        "Party size shows a joint numeric-text pattern",
        "Numeric and text evidence are integrated through a bounded joint display.",
        responsible_party=actor.id,
        provenance=provenance(actor, "human-inference"),
        statement="The CRISP-T numeric and text analyses converge partially on dining-context variation, but the evidence is insufficient for a causal or universal interpretation.",
        supported_by=[numeric_evidence.id, text_evidence.id, cross_modal_evidence.id],
        challenged_by=[numeric_evidence.id],
        alternatives=[contradiction.id],
        status=ArtifactStatus.UNDER_REVIEW,
    )

    registry.link(numeric_evidence.id, inference.id, LinkType.SUPPORTS)
    registry.link(text_evidence.id, inference.id, LinkType.SUPPORTS)
    registry.link(cross_modal_evidence.id, inference.id, LinkType.SUPPORTS)
    registry.link(numeric_evidence.id, contradiction.id, LinkType.CONTRADICTS)
    registry.link(assumption.id, inference.id, LinkType.DEPENDS_ON)
    registry.link(construct.id, proposition.id, LinkType.REFINES)
    registry.link(inference.id, proposition.id, LinkType.DERIVED_FROM)
    registry.link(inference.id, contradiction.id, LinkType.CONSIDERS)

    joint_display = registry.create(
        JointDisplay,
        "Tipping triangulation joint display",
        "Compare text sentiment/topic, numeric tip behavior, and dining context.",
        responsible_party=actor.id,
        provenance=provenance(actor, "joint-display-specification"),
        question="Do party size and dining context show a consistent pattern across numeric tipping, text sentiment, and topic structure?",
        evidence_streams=[
            {
                "stream_id": "party_size",
                "label": "Party size",
                "role": "numeric",
                "type": "dataframe_column",
                "selector": "size",
                "unit": "people",
                "datatype": "integer",
                "join_key": "id",
            },
            {
                "stream_id": "tip_percentage",
                "label": "Tip percentage",
                "role": "numeric",
                "type": "dataframe_column",
                "selector": "tip_pct",
                "unit": "percent",
                "datatype": "float",
                "join_key": "id",
            },
            {
                "stream_id": "smoker_status",
                "label": "Smoker status",
                "role": "context",
                "type": "dataframe_column",
                "selector": "smoker_yes",
                "unit": "0=no, 1=yes",
                "datatype": "binary",
                "join_key": "id",
            },
            {
                "stream_id": "lunch_service",
                "label": "Lunch service",
                "role": "context",
                "type": "dataframe_column",
                "selector": "time_lunch",
                "unit": "0=dinner, 1=lunch",
                "datatype": "binary",
                "join_key": "id",
            },
            {
                "stream_id": "representative_row",
                "label": "Representative tips observation",
                "role": "context",
                "type": "dataframe_row",
                "selector": "0",
                "join_key": "id",
            },
            {
                "stream_id": "tip_000_summary",
                "label": "Tip 000 source summary",
                "role": "qualitative",
                "type": "document",
                "selector": "tip-000",
                "join_key": "id",
                "description": "Generated source-linked summary, not a qualitative interview account",
            },
            {
                "stream_id": "integration_goal",
                "label": "Integration goal",
                "role": "context",
                "type": "corpus_metadata",
                "selector": "integration_goal",
            },
        ],
        comparison_dimensions=[
            "party_size",
            "tip_pct",
            "sentiment",
            "LDA_topic",
            "smoker",
            "time",
            "day",
        ],
        desired_output_fields=[
            "numeric_result",
            "text_result",
            "meta-inference",
            "integration_status",
            "unresolved",
        ],
        meta_inference=inference.id,
        integration_status="complementarity",
        unit_of_analysis="Dining observation linked by stable document and DataFrame ID",
        linkage={
            "method": "id",
            "text_key": "document.id",
            "numeric_key": "id",
            "aggregation": "one-to-one",
            "coverage": "244 source-linked observations",
        },
    )
    registry.link(joint_display.id, inference.id, LinkType.MATERIALIZES)

    theory_path = registry.create(
        TheoryPath,
        "Mixed-data dining context theory path",
        "Exploratory path from context and evidence to an inference.",
        responsible_party=actor.id,
        provenance=provenance(actor, "theory-path-proposal"),
        artifact_ids=[
            assumption.id,
            construct.id,
            numeric_evidence.id,
            text_evidence.id,
            cross_modal_evidence.id,
            proposition.id,
            contradiction.id,
            inference.id,
            joint_display.id,
        ],
        edge_ids=[link.id for link in corpus.epl.links],
        scope="Exploratory mixed-data theory; no causal claim",
    )

    print_json("Text-analysis evidence", text_evidence.model_dump(mode="json"))
    print_json("Numeric-analysis evidence", numeric_evidence.model_dump(mode="json"))
    print_json("Cross-modal evidence", cross_modal_evidence.model_dump(mode="json"))
    print_json("Inference", inference.model_dump(mode="json"))

    return {
        "assumption": assumption.id,
        "construct": construct.id,
        "numeric_evidence": numeric_evidence.id,
        "text_evidence": text_evidence.id,
        "cross_modal_evidence": cross_modal_evidence.id,
        "contradiction": contradiction.id,
        "proposition": proposition.id,
        "inference": inference.id,
        "joint_display": joint_display.id,
        "theory_path": theory_path.id,
    }


def validate_integrate_and_review(corpus: Corpus, ids: dict[str, str]) -> None:
    section("7. Validate, materialize, assess confidence, and request human review")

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

    actor = human_actor()
    confidence = ConfidenceService(corpus)
    heuristic = confidence.assess(ids["inference"])
    print_json("Heuristic confidence", heuristic.model_dump(mode="json"))

    override = confidence.set_manual(
        ids["inference"],
        actor,
        "The researcher accepted the triangulated result as exploratory and retained the context alternative.",
        label="moderate",
        score=0.62,
    )
    print_json("Human confidence override", override.model_dump(mode="json"))

    warnings = FeedbackMonitor(corpus).monitor()
    print_json("Monitor warnings", [warning.__dict__ for warning in warnings])

    decisions = DecisionService(corpus)
    try:
        decisions.approve(
            ids["inference"],
            requested_action="activate",
            rationale="AI approval attempted",
            actor=tool_actor("ai-demo", "AI Demonstration"),
        )
    except PermissionError as exc:
        print("AI approval blocked:", exc)

    inference = next(
        artifact for artifact in corpus.epl.artifacts if artifact.id == ids["inference"]
    )
    decision = decisions.approve(
        ids["inference"],
        requested_action="activate",
        rationale="Numeric, text, and cross-modal evidence were reviewed together; causal and coding limitations remain explicit.",
        actor=actor,
        target_version=inference.version,
        alternatives_considered=[ids["contradiction"]],
    )
    print_json("Human decision", decision.model_dump(mode="json"))


def query_and_export(corpus: Corpus, ids: dict[str, str], out_dir: Path) -> None:
    section("8. Query lineage and export graph/progressive representations")

    queries = LineageQuery(corpus)
    for name in (
        "why",
        "evidence",
        "assumptions",
        "contradictions",
        "alternatives",
        "history",
    ):
        result = getattr(queries, name)(ids["inference"])
        print_json(f"Lineage: {name}", result.__dict__)

    print_json(
        "Summary representation",
        artifact_representation(corpus, ids["inference"], "summary"),
    )
    print_json(
        "Detail representation",
        artifact_representation(corpus, ids["inference"], "detail"),
    )

    graph = EplGraph(corpus)
    graph.export_json(out_dir / "tips-extended-epl.json")
    graph.export_graphml(out_dir / "tips-extended-epl.graphml")
    graph.export_gexf(out_dir / "tips-extended-epl.gexf")

    projection = out_dir / "epl-projection"
    report = YamlProjectSerializer(corpus).export_projection(projection)
    print_json("YAML export", report.model_dump(mode="json"))


def save_and_reload(corpus: Corpus, out_dir: Path) -> None:
    section("9. Save and reload the complete triangulated corpus")

    writer = ReadData(corpus=corpus)
    writer.write_corpus_to_json(str(out_dir), corpus=corpus)
    restored = ReadData().read_corpus_from_json(str(out_dir))

    if restored.df is None:
        raise RuntimeError("Restored corpus lost its DataFrame")  # noqa: TRY003

    print("Restored corpus:", restored.id)
    print("Restored DataFrame rows:", len(restored.df))
    print("Restored documents:", len(restored.documents))
    print("Restored EPL artifacts:", len(restored.epl.artifacts))
    print("Restored EPL links:", len(restored.epl.links))
    print("Restored audit events:", len(restored.epl.audit_events))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extended CRISP-T EPL triangulation demo"
    )
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--out", default="workspace/epl-tips-extended")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)

    tips = download_tips(args.url, out_dir)
    corpus = create_corpus(tips, args.url)

    text_analysis = run_text_analysis(corpus)
    numeric_analysis = run_numeric_analysis(corpus)

    print_json("Text-analysis summary", text_analysis)
    print_json(
        "Numeric-analysis summary",
        {
            "kmeans_members": [
                len(group) for group in numeric_analysis["kmeans_members"]
            ],
            "numeric_regression": numeric_analysis["numeric_regression"],
            "decision_tree_ranked": numeric_analysis["decision_tree_ranked"],
            "sentiment_regression": numeric_analysis["sentiment_regression"],
        },
    )

    migration_preview(corpus)
    ids = build_epl(corpus, text_analysis, numeric_analysis)
    validate_integrate_and_review(corpus, ids)
    query_and_export(corpus, ids, out_dir)
    save_and_reload(corpus, out_dir)

    section("Extended EPL triangulation demo complete")
    print(
        "The result includes real CRISP-T text and numeric analysis, source-linked evidence,"
    )
    print(
        "a joint display, alternatives, confidence, a human decision, theory lineage,"
    )
    print("YAML, graph exports, and saved corpus JSON/CSV.")


if __name__ == "__main__":
    main()
