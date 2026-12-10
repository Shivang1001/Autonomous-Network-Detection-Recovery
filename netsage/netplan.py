"""Addressing plan and destination-based forwarding tables for a Topology (pure logic, no kernel)."""
from __future__ import annotations

from .topology import Topology


class NetPlan:
    def __init__(self, topo: Topology):
        self.topo = topo
        self.loopback = {n: f"10.255.0.{i + 1}" for i, n in enumerate(sorted(topo.nodes))}
        self.link_ip: dict[tuple[str, str], str] = {}    # (node, neighbour) -> node's IP on that link
        self.iface: dict[tuple[str, str], str] = {}      # (node, neighbour) -> interface name on node
        self.subnet: dict[str, str] = {}
        for i, lid in enumerate(sorted(topo.links), start=1):
            l = topo.links[lid]
            self.subnet[lid] = f"10.0.{i}.0/24"
            self.link_ip[(l.a, l.b)], self.link_ip[(l.b, l.a)] = f"10.0.{i}.1", f"10.0.{i}.2"
            self.iface[(l.a, l.b)], self.iface[(l.b, l.a)] = f"{l.a}-{l.b}", f"{l.b}-{l.a}"
        self.ip_to_node = {ip: n for n, ip in self.loopback.items()}
        for (n, _), ip in self.link_ip.items():
            self.ip_to_node[ip] = n

    def ends(self, lid: str) -> list[tuple[str, str]]:
        """[(node, interface), (node, interface)] for both ends of a link."""
        l = self.topo.links[lid]
        return [(l.a, self.iface[(l.a, l.b)]), (l.b, self.iface[(l.b, l.a)])]

    def compute_fib(self, avoid_links=frozenset(), avoid_nodes=frozenset()) -> dict[str, dict[str, str]]:
        """fib[node][destination] = next-hop node (shortest path, deterministic)."""
        fib: dict[str, dict[str, str]] = {n: {} for n in self.topo.nodes}
        for src in self.topo.nodes:
            for dst in self.topo.nodes:
                if src != dst:
                    path = self.topo.shortest_path(src, dst, avoid_links, avoid_nodes)
                    if path:
                        fib[src][dst] = path[1]
        return fib

    @staticmethod
    def walk(fib, src: str, dst: str) -> list[str] | None:
        """Follow next hops from src to dst; None on a missing entry or a loop."""
        path, node = [src], src
        while node != dst:
            node = fib.get(node, {}).get(dst)
            if node is None or node in path:
                return None
            path.append(node)
        return path
