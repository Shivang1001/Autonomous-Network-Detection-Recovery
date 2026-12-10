from __future__ import annotations

import heapq
from dataclasses import dataclass


def link_id(a: str, b: str) -> str:
    """Canonical (alphabetical) undirected link id, e.g. link_id('s3','h4') -> 'h4-s3'."""
    return "-".join(sorted((a, b)))


@dataclass(frozen=True)
class Link:
    a: str
    b: str
    cost: int = 1
    latency_ms: float = 2.0   # base one-way latency

    @property
    def id(self) -> str:
        return link_id(self.a, self.b)


class Topology:
    def __init__(self, nodes: dict[str, str], links: list[Link], flows: list[tuple[str, str]]):
        self.nodes = dict(nodes)
        self.links = {l.id: l for l in links}
        self.flows = list(flows)
        self.adj: dict[str, dict[str, Link]] = {n: {} for n in self.nodes}
        for l in links:
            self.adj[l.a][l.b] = l
            self.adj[l.b][l.a] = l

    def hosts(self) -> list[str]:
        return sorted(n for n, k in self.nodes.items() if k == "host")

    def switches(self) -> list[str]:
        return sorted(n for n, k in self.nodes.items() if k == "switch")

    def shortest_path(self, src, dst, avoid_links=frozenset(), avoid_nodes=frozenset()):
        """Deterministic Dijkstra. Returns a node list or None."""
        if src in avoid_nodes or dst in avoid_nodes:
            return None
        heap = [(0, (src,))]
        seen: set[str] = set()
        while heap:
            cost, path = heapq.heappop(heap)
            node = path[-1]
            if node == dst:
                return list(path)
            if node in seen:
                continue
            seen.add(node)
            for nb in sorted(self.adj[node]):
                link = self.adj[node][nb]
                if nb in seen or nb in avoid_nodes or link.id in avoid_links:
                    continue
                heapq.heappush(heap, (cost + link.cost, path + (nb,)))
        return None

    def path_links(self, path) -> list[str]:
        return [link_id(a, b) for a, b in zip(path, path[1:])]

    def describe(self) -> str:
        lines = ["TOPOLOGY",
                 "hosts: " + ", ".join(self.hosts()),
                 "switches: " + ", ".join(self.switches()),
                 "links (ids are alphabetical; cost; base one-way latency):"]
        for lid, l in sorted(self.links.items()):
            lines.append(f"  {lid} cost={l.cost} latency={l.latency_ms}ms")
        lines.append("monitored flows: " + ", ".join(f"{s}>{d}" for s, d in self.flows))
        return "\n".join(lines)

    @classmethod
    def default(cls) -> "Topology":
        nodes = {"h1": "host", "h2": "host", "h3": "host", "h4": "host",
                 "s1": "switch", "s2": "switch", "s3": "switch", "s4": "switch"}
        links = [
            Link("h1", "s1", 1, 2.0), Link("h2", "s1", 1, 2.0),
            Link("s1", "s2", 1, 3.0), Link("s2", "s3", 1, 4.0),
            Link("s3", "h4", 1, 2.0), Link("s2", "h3", 1, 2.0),
            # backup path s1-s4-s3 (higher cost, so unused until a reroute)
            Link("s1", "s4", 2, 5.0), Link("s4", "s3", 2, 5.0),
        ]
        flows = [("h1", "h4"), ("h2", "h4"), ("h1", "h3"), ("h2", "h3"), ("h3", "h4")]
        return cls(nodes, links, flows)
