"""Static road network: links with flow-dependent travel times and OD demand.

Link travel time is ``t(x) = a + b * (x / capacity) ** p``.
The BPR function ``t0 * (1 + alpha * (x / c) ** beta)`` is the special case
``a = t0, b = t0 * alpha, p = beta``. Capacity is the lever that the ripple
scan perturbs, so a link with ``b == 0`` has a capacity-insensitive time.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np


@dataclass(frozen=True)
class Link:
    id: str
    tail: str
    head: str
    a: float
    b: float
    capacity: float
    p: float = 1.0

    def __post_init__(self) -> None:
        if self.a < 0 or self.b < 0:
            raise ValueError(f"link {self.id}: a and b must be non-negative")
        if self.capacity <= 0:
            raise ValueError(f"link {self.id}: capacity must be positive")
        if self.p < 1:
            raise ValueError(f"link {self.id}: p must be >= 1 for convexity")


@dataclass(frozen=True)
class Network:
    links: tuple[Link, ...]
    demand: dict[tuple[str, str], float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        ids = [link.id for link in self.links]
        if len(ids) != len(set(ids)):
            raise ValueError("link ids must be unique")
        for (o, d), q in self.demand.items():
            if q < 0:
                raise ValueError(f"demand {o}->{d} is negative")

    # --- vectorised link quantities -------------------------------------
    @property
    def link_ids(self) -> list[str]:
        return [link.id for link in self.links]

    def index(self, link_id: str) -> int:
        return self.link_ids.index(link_id)

    def _params(self) -> tuple[np.ndarray, ...]:
        a = np.array([l.a for l in self.links], dtype=float)
        b = np.array([l.b for l in self.links], dtype=float)
        c = np.array([l.capacity for l in self.links], dtype=float)
        p = np.array([l.p for l in self.links], dtype=float)
        return a, b, c, p

    def travel_time(self, x: np.ndarray) -> np.ndarray:
        a, b, c, p = self._params()
        return a + b * (x / c) ** p

    def travel_time_derivative(self, x: np.ndarray) -> np.ndarray:
        a, b, c, p = self._params()
        safe_x = np.maximum(x, 0.0)
        return b * p * safe_x ** (p - 1) / c**p

    def travel_time_second_derivative(self, x: np.ndarray) -> np.ndarray:
        a, b, c, p = self._params()
        safe_x = np.maximum(x, 1e-12)
        out = b * p * (p - 1) * safe_x ** (p - 2) / c**p
        return np.where(p == 1, 0.0, out)

    def total_travel_time(self, x: np.ndarray) -> float:
        """System cost J: vehicle-time summed over links."""
        return float(np.sum(x * self.travel_time(x)))

    # --- edits used by levers -------------------------------------------
    def with_capacity_scaled(self, link_id: str, factor: float) -> "Network":
        links = tuple(
            replace(l, capacity=l.capacity * factor) if l.id == link_id else l
            for l in self.links
        )
        return replace(self, links=links)

    def without_link(self, link_id: str) -> "Network":
        links = tuple(l for l in self.links if l.id != link_id)
        if len(links) == len(self.links):
            raise KeyError(link_id)
        return replace(self, links=links)
