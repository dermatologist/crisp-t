from dataclasses import dataclass, field

import networkx as nx

from .models import LinkStatus, LinkType


@dataclass
class LineageResult:
    summary: str
    nodes: list[str] = field(default_factory=list)
    links: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    omitted_count: int = 0
    audit_history: list[dict] = field(default_factory=list)
    confidence_history: list[dict] = field(default_factory=list)


class LineageQuery:
    def __init__(self, corpus):
        self.corpus = corpus

    def _artifact_map(self):
        return {artifact.id: artifact for artifact in self.corpus.epl.artifacts}

    def _active_links(self, include_status=None):
        active_status = {LinkStatus.APPROVED, LinkStatus.PROPOSED}
        if include_status:
            active_status = set(include_status)
        return [link for link in self.corpus.epl.links if link.status in active_status]

    def _walk_ancestors(self, artifact_id: str, allowed_types=None, depth=None):
        allowed_types = set(
            allowed_types
            or {
                LinkType.SUPPORTS,
                LinkType.DERIVED_FROM,
                LinkType.DEPENDS_ON,
                LinkType.CONSIDERS,
                LinkType.REFINES,
            }
        )
        nodes = {artifact_id}
        links = []
        frontier = {artifact_id}
        current_depth = 0
        while frontier and (depth is None or current_depth < depth):
            next_frontier = set()
            for link in self._active_links():
                if link.target in frontier and link.type in allowed_types:
                    nodes.add(link.source)
                    links.append(link.id)
                    next_frontier.add(link.source)
            frontier = next_frontier
            current_depth += 1
        return sorted(nodes), sorted(set(links))

    def why(self, artifact_id: str):
        nodes, links = self._walk_ancestors(
            artifact_id,
            allowed_types={
                LinkType.SUPPORTS,
                LinkType.DERIVED_FROM,
                LinkType.DEPENDS_ON,
            },
        )
        return LineageResult("Active evidence and dependency lineage", nodes, links)

    def evidence(self, artifact_id: str):
        nodes, links = self._walk_ancestors(
            artifact_id,
            allowed_types={LinkType.SUPPORTS, LinkType.DERIVED_FROM},
        )
        artifact_map = self._artifact_map()
        evidence_nodes = [
            node
            for node in nodes
            if node in artifact_map and artifact_map[node].type == "evidence_bundle"
        ]
        evidence_nodes.append(artifact_id)
        return LineageResult(
            "Evidence reachable for artifact", sorted(set(evidence_nodes)), links
        )

    def assumptions(self, artifact_id: str):
        nodes, links = self._walk_ancestors(
            artifact_id,
            allowed_types={LinkType.DEPENDS_ON, LinkType.REFINES},
        )
        artifact_map = self._artifact_map()
        assumptions = [
            node
            for node in nodes
            if node in artifact_map and artifact_map[node].type == "assumption"
        ]
        return LineageResult(
            "Assumptions reachable for artifact", sorted(set(assumptions)), links
        )

    def contradictions(self, artifact_id: str):
        nodes = {artifact_id}
        links = []
        for link in self._active_links(include_status=None):
            if link.type == LinkType.CONTRADICTS and (
                link.target == artifact_id or link.source == artifact_id
            ):
                nodes.add(link.source)
                nodes.add(link.target)
                links.append(link.id)
        return LineageResult("Contradiction paths", sorted(nodes), sorted(set(links)))

    def alternatives(self, artifact_id: str):
        nodes = {artifact_id}
        links = []
        for link in self._active_links(include_status=None):
            if link.type == LinkType.CONSIDERS and (
                link.target == artifact_id or link.source == artifact_id
            ):
                nodes.add(link.source)
                nodes.add(link.target)
                links.append(link.id)
        return LineageResult(
            "Alternative explanations", sorted(nodes), sorted(set(links))
        )

    def impact(self, artifact_id: str):
        nodes = {artifact_id}
        links = []
        frontier = {artifact_id}
        while frontier:
            next_frontier = set()
            for link in self._active_links():
                if link.source in frontier and link.type in {
                    LinkType.DEPENDS_ON,
                    LinkType.DERIVED_FROM,
                    LinkType.SUPPORTS,
                }:
                    nodes.add(link.target)
                    links.append(link.id)
                    next_frontier.add(link.target)
            frontier = next_frontier
        return LineageResult(
            "Artifacts impacted by artifact", sorted(nodes), sorted(set(links))
        )

    def path(self, start_id: str, end_id: str):
        graph = nx.MultiDiGraph()
        for artifact in self.corpus.epl.artifacts:
            graph.add_node(artifact.id)
        for link in self._active_links():
            graph.add_edge(
                link.source, link.target, key=link.id, relation=link.type.value
            )
        try:
            selected = list(nx.all_shortest_paths(graph, start_id, end_id))
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            selected = []
        nodes = set(selected[0]) if selected else set()
        links = []
        if selected:
            for source, target in zip(selected[0], selected[0][1:], strict=False):
                edges = graph.get_edge_data(source, target) or {}
                links.extend(sorted(edges))
        return LineageResult("Selected lineage path", sorted(nodes), sorted(set(links)))

    def subgraph(self, artifact_id: str, depth: int = 1, include_status=None):
        nodes, links = self._walk_ancestors(
            artifact_id,
            depth=depth,
        )
        statuses = (
            set(include_status)
            if include_status
            else {
                LinkStatus.APPROVED,
                LinkStatus.PROPOSED,
            }
        )
        links = [
            link_id
            for link_id in links
            if next(
                (link.status for link in self.corpus.epl.links if link.id == link_id),
                None,
            )
            in statuses
        ]
        return LineageResult("Bounded EPL subgraph", nodes, links)

    def history(self, artifact_id: str):
        artifact_map = self._artifact_map()
        artifact = artifact_map.get(artifact_id)
        nodes = [artifact_id] if artifact else []
        links = sorted(
            link.id
            for link in self.corpus.epl.links
            if link.source == artifact_id or link.target == artifact_id
        )
        audit_history = [
            event.model_dump(mode="json")
            for event in self.corpus.epl.audit_events
            if event.target_artifact == artifact_id
        ]
        confidence_history = (
            [
                assessment.model_dump(mode="json")
                for assessment in artifact.confidence_history
            ]
            if artifact
            else []
        )
        return LineageResult(
            "Artifact audit and confidence history",
            nodes,
            links,
            audit_history=audit_history,
            confidence_history=confidence_history,
        )


def artifact_representation(corpus, artifact_id: str, level: str = "summary"):
    artifact = next(
        (item for item in corpus.epl.artifacts if item.id == artifact_id), None
    )
    if artifact is None:
        raise KeyError(f"Unknown EPL artifact: {artifact_id}")  # noqa: TRY003
    if level == "summary":
        contradictions = sum(
            1
            for link in corpus.epl.links
            if link.target == artifact_id and link.type == LinkType.CONTRADICTS
        )
        sources = getattr(artifact, "references", [])
        confidence = artifact.confidence.label if artifact.confidence else None
        return {
            "id": artifact.id,
            "type": artifact.type,
            "title": artifact.title,
            "status": artifact.status.value,
            "confidence": confidence,
            "source_count": len(sources),
            "contradiction_count": contradictions,
            "responsible_party": artifact.responsible_party,
        }
    if level == "detail":
        result = artifact.model_dump(mode="json")
        result["links"] = [
            link.model_dump(mode="json")
            for link in corpus.epl.links
            if link.source == artifact_id or link.target == artifact_id
        ]
        return result
    if level == "raw":
        return {
            "artifact": artifact.model_dump(mode="json"),
            "audit": [
                event.model_dump(mode="json")
                for event in corpus.epl.audit_events
                if event.target_artifact == artifact_id
            ],
            "history": [
                assessment.model_dump(mode="json")
                for assessment in artifact.confidence_history
            ],
        }
    raise ValueError(f"Unknown representation level: {level}")  # noqa: TRY003
