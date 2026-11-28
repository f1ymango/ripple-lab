"""Ripple scan: what each lever does to network cost, before and after drivers react.

For every link the scan applies two levers and measures the change in total
travel time J:

* **capacity** -- scale the link's capacity by ``capacity_factor``.
  ``instant`` holds every route fixed (the naive, local reading of the change);
  ``adapted`` lets routing re-equilibrate under the chosen behaviour.
* **closure** -- remove the link. Routes cannot be held fixed when a used link
  disappears, so there is no instant value; the naive expectation is that a
  closure never lowers J.

A lever is **counter-intuitive** when the adapted effect has the opposite sign
to the naive expectation. Under user-equilibrium behaviour that is the
signature of Braess's paradox: added capacity raises J, or a closure lowers it.

``footprint`` gives the adapted change in vehicle-time on every link, so the
effect can be located as well as measured.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .assignment import Behaviour, solve
from .network import Network

Lever = Literal["capacity", "closure"]


@dataclass(frozen=True)
class LeverEffect:
    link_id: str
    lever: Lever
    instant: float | None
    adapted: float | None
    footprint: dict[str, float]
    counter_intuitive: bool
    note: str = ""

    @property
    def spillover(self) -> float:
        """Adapted vehicle-time added on links other than the lever's own link."""
        return sum(v for k, v in self.footprint.items() if k != self.link_id and v > 0)


def _link_cost(network: Network, x: np.ndarray) -> dict[str, float]:
    return dict(zip(network.link_ids, (x * network.travel_time(x)).tolist()))


def _footprint(before: dict[str, float], after: dict[str, float], tol: float) -> dict[str, float]:
    out = {}
    for link_id in before.keys() | after.keys():
        delta = after.get(link_id, 0.0) - before.get(link_id, 0.0)
        if abs(delta) > tol:
            out[link_id] = delta
    return dict(sorted(out.items(), key=lambda kv: -abs(kv[1])))


def scan(
    network: Network,
    behaviour: Behaviour = "ue",
    capacity_factor: float = 1.1,
    rel_tol: float = 1e-6,
) -> list[LeverEffect]:
    if capacity_factor <= 1:
        raise ValueError("capacity_factor must be > 1 (a capacity increase)")
    base = solve(network, behaviour)
    j0 = base.total_travel_time
    tol = rel_tol * max(j0, 1.0)
    base_cost = _link_cost(network, base.link_flow)
    effects: list[LeverEffect] = []

    for link in network.links:
        # capacity lever
        bigger = network.with_capacity_scaled(link.id, capacity_factor)
        instant = bigger.total_travel_time(base.link_flow) - j0
        after = solve(bigger, behaviour)
        adapted = after.total_travel_time - j0
        effects.append(
            LeverEffect(
                link_id=link.id,
                lever="capacity",
                instant=instant,
                adapted=adapted,
                footprint=_footprint(base_cost, _link_cost(bigger, after.link_flow), tol),
                counter_intuitive=(instant < -tol and adapted > tol)
                or (instant > tol and adapted < -tol),
            )
        )

        # closure lever
        closed = network.without_link(link.id)
        try:
            after = solve(closed, behaviour)
        except ValueError as exc:
            effects.append(
                LeverEffect(link.id, "closure", None, None, {}, False, note=str(exc))
            )
            continue
        adapted = after.total_travel_time - j0
        effects.append(
            LeverEffect(
                link_id=link.id,
                lever="closure",
                instant=None,
                adapted=adapted,
                footprint=_footprint(base_cost, _link_cost(closed, after.link_flow), tol),
                counter_intuitive=adapted < -tol,
            )
        )
    return effects
