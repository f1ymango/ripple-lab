"""Static traffic assignment: user equilibrium (UE) and system optimum (SO).

UE is what drivers reach on their own: every used route between an origin and
destination has the same, minimal travel time (Wardrop's first principle).
SO is the routing that minimises total travel time (Wardrop's second
principle); it is UE computed on marginal link costs ``t + x * t'``.

The solver is path-based gradient projection (Jayakrishnan et al., 1994) with
column generation. It reaches very small equilibrium gaps on small networks,
which the ripple scan needs because it differences two equilibria.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .network import Network

Behaviour = Literal["ue", "so"]
Path = tuple[int, ...]


@dataclass(frozen=True)
class Assignment:
    behaviour: Behaviour
    link_flow: np.ndarray
    paths: dict[tuple[str, str], list[Path]]
    path_flow: dict[tuple[str, str], list[float]]
    relative_gap: float
    iterations: int
    total_travel_time: float


class _Graph:
    def __init__(self, network: Network) -> None:
        self.out: dict[str, list[tuple[int, str]]] = {}
        for i, link in enumerate(network.links):
            self.out.setdefault(link.tail, []).append((i, link.head))

    def shortest_path(self, costs: np.ndarray, origin: str, dest: str) -> Path | None:
        best = {origin: 0.0}
        via: dict[str, tuple[str, int]] = {}
        heap = [(0.0, origin)]
        done: set[str] = set()
        while heap:
            d, node = heapq.heappop(heap)
            if node in done:
                continue
            done.add(node)
            if node == dest:
                break
            for i, head in self.out.get(node, []):
                nd = d + costs[i]
                if nd < best.get(head, np.inf):
                    best[head] = nd
                    via[head] = (node, i)
                    heapq.heappush(heap, (nd, head))
        if dest not in done:
            return None
        links: list[int] = []
        node = dest
        while node != origin:
            node, i = via[node]
            links.append(i)
        return tuple(reversed(links))


def _cost_and_derivative(network: Network, x: np.ndarray, behaviour: Behaviour):
    t = network.travel_time(x)
    dt = network.travel_time_derivative(x)
    if behaviour == "ue":
        return t, dt
    d2t = network.travel_time_second_derivative(x)
    return t + x * dt, 2 * dt + x * d2t


def relative_gap(network: Network, x: np.ndarray, behaviour: Behaviour) -> float:
    graph = _Graph(network)
    costs, _ = _cost_and_derivative(network, x, behaviour)
    used = float(np.sum(x * costs))
    shortest = 0.0
    for (o, d), q in network.demand.items():
        path = graph.shortest_path(costs, o, d)
        shortest += q * float(np.sum(costs[list(path)]))
    return 0.0 if used <= 0 else (used - shortest) / used


def solve(
    network: Network,
    behaviour: Behaviour = "ue",
    tol: float = 1e-12,
    max_iter: int = 10_000,
) -> Assignment:
    if behaviour not in ("ue", "so"):
        raise ValueError(f"unknown behaviour {behaviour!r}")
    graph = _Graph(network)
    n = len(network.links)
    x = np.zeros(n)
    paths: dict[tuple[str, str], list[Path]] = {}
    flows: dict[tuple[str, str], list[float]] = {}
    ods = sorted(od for od, q in network.demand.items() if q > 0)

    free_costs, _ = _cost_and_derivative(network, x, behaviour)
    for od in ods:
        path = graph.shortest_path(free_costs, *od)
        if path is None:
            raise ValueError(f"no route for demand {od[0]}->{od[1]}")
        q = network.demand[od]
        paths[od], flows[od] = [path], [q]
        x[list(path)] += q

    gap, iteration = np.inf, 0
    for iteration in range(1, max_iter + 1):
        for od in ods:
            costs, deriv = _cost_and_derivative(network, x, behaviour)
            new_path = graph.shortest_path(costs, *od)
            if new_path not in paths[od]:
                paths[od].append(new_path)
                flows[od].append(0.0)
            path_costs = [float(np.sum(costs[list(p)])) for p in paths[od]]
            best = int(np.argmin(path_costs))
            best_links = set(paths[od][best])
            for k, path in enumerate(paths[od]):
                diff = path_costs[k] - path_costs[best]
                if k == best or flows[od][k] <= 0 or diff <= 0:
                    continue
                differing = list(set(path) ^ best_links)
                denom = float(np.sum(deriv[differing]))
                shift = flows[od][k] if denom <= 0 else min(flows[od][k], diff / denom)
                flows[od][k] -= shift
                flows[od][best] += shift
                x[list(path)] -= shift
                x[list(paths[od][best])] += shift
            np.maximum(x, 0.0, out=x)
        gap = relative_gap(network, x, behaviour)
        if gap < tol:
            break

    return Assignment(
        behaviour=behaviour,
        link_flow=x.copy(),
        paths=paths,
        path_flow={od: list(f) for od, f in flows.items()},
        relative_gap=gap,
        iterations=iteration,
        total_travel_time=network.total_travel_time(x),
    )
