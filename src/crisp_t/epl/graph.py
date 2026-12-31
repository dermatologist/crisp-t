import json
from pathlib import Path

import networkx as nx

from .models import LinkStatus


class EplGraph:
    def __init__(self, corpus):
        self.corpus = corpus

    def build(self, include_status=None):
        graph = nx.MultiDiGraph()
        graph.graph["epl_schema_version"] = self.corpus.epl.schema_version

        for artifact in self.corpus.epl.artifacts:
            graph.add_node(
                artifact.id,
                type=artifact.type,
                status=artifact.status.value,
                summary=artifact.summary,
                confidence=(
                    artifact.confidence.label if artifact.confidence else "unknown"
                ),
                responsible_party=artifact.responsible_party,
            )

        included_status = set(
            include_status or {LinkStatus.APPROVED, LinkStatus.PROPOSED}
        )
        for link in self.corpus.epl.links:
            if link.status not in included_status:
                continue
            graph.add_edge(
                link.source,
                link.target,
                key=link.id,
                relation=link.type.value,
                status=link.status.value,
                provenance=link.provenance.model_dump_json(),
            )
        return graph

    def export_json(self, path):
        path = Path(path)
        graph = self.build()
        payload = {
            "directed": graph.is_directed(),
            "multigraph": graph.is_multigraph(),
            "schema_version": graph.graph["epl_schema_version"],
            "nodes": [{"id": node, **data} for node, data in graph.nodes(data=True)],
            "links": [
                {
                    "id": data.get("key", key),
                    "source": source,
                    "target": target,
                    "relation": data.get("relation"),
                    "status": data.get("status"),
                }
                for source, target, key, data in graph.edges(keys=True, data=True)
            ],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def export_graphml(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        nx.write_graphml(self.build(), path)

    def export_gexf(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        nx.write_gexf(self.build(), path)
