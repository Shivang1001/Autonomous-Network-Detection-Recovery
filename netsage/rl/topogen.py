"""Random connected topologies: train on one size range, test on larger unseen ones."""
from __future__ import annotations

import itertools

from ..topology import Link, Topology


def random_topology(rng, n_switches: int, extra_edge_frac: float = 0.6) -> Topology:
    sw = [f"s{i + 1}" for i in range(n_switches)]
    pairs: set[tuple[str, str]] = set()
    order = sw[:]
    rng.shuffle(order)
    for i in range(1, len(order)):                       # random spanning tree => connected
        pairs.add(tuple(sorted((order[i], order[rng.randrange(i)]))))
    for _ in range(int(extra_edge_frac * n_switches)):   # extra edges => redundancy / alternate paths
        a, b = rng.sample(sw, 2)
        pairs.add(tuple(sorted((a, b))))
    links = [Link(a, b, 1 if rng.random() < 0.7 else 2, round(rng.uniform(2.0, 6.0), 1)) for a, b in sorted(pairs)]

    n_hosts = rng.randint(max(4, n_switches // 2 + 2), n_switches + 2)
    hosts = [f"h{i + 1}" for i in range(n_hosts)]
    for h in hosts:
        links.append(Link(h, rng.choice(sw), 1, 2.0))
    nodes = {**{h: "host" for h in hosts}, **{s: "switch" for s in sw}}

    all_pairs = list(itertools.combinations(hosts, 2))
    rng.shuffle(all_pairs)
    flows = [(a, b) if rng.random() < 0.5 else (b, a) for a, b in all_pairs[: min(len(all_pairs), rng.randint(5, 9))]]
    return Topology(nodes, links, flows)
