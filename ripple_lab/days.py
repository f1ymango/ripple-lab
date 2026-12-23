"""Days to control: demand, an incident, and a trip pattern that differs from
the historical one. What a day holds is the truth; what a controller may know
of it is :mod:`ripple_lab.supervisor`'s business.

A day lasts 90 minutes: the scenario's demand rises for 10 minutes, holds to
minute 30 and is gone by minute 40 (docs/scenario-generators-plan.md), so
that queues can drain before the clock stops."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from . import settings as st

PERIODS = 18  # of 5 minutes
HORIZON_S = 5400.0
SPLIT_NOISE = 0.3  # log-normal, per origin-destination pair


class Day(NamedTuple):
    level: np.ndarray  # (origins, periods) multiplies the origin's historical demand
    split: np.ndarray  # (origins, destinations) multiplies the pair's historical share; origin totals unchanged
    open_: np.ndarray  # (links, periods) share of capacity open: the incident
    note: dict


def destinations(sc: dict) -> list[str]:
    """In the order of the world model's ``Routes.od``."""
    return list(dict.fromkeys(r["destination_node_id"] for r in sc["demand"]))


def draw(rng, net: st.Network, od: np.ndarray, level: tuple[float, float], incident: float, periods: int = PERIODS) -> Day:
    """``level``: range of the mean demand level; ``incident``: its chance.
    ``od``: historical shares (origins, destinations)."""
    n = len(net.origins)
    mean = rng.uniform(*level)
    lv = mean * np.exp(rng.normal(0, 0.2, (n, 1))) * np.exp(rng.normal(0, 0.1, (n, periods)))
    split = np.exp(rng.normal(0, SPLIT_NOISE, od.shape))
    split = split / (od * split).sum(1, keepdims=True)
    s = st.neutral(net, periods)
    inc = st.incident(rng, net, s, p=incident)
    return Day(lv, split, s.open_, {"mean_level": float(mean), "incident": inc})


def plant_level(day: Day, dests: list[str], engine_dests: list[str]) -> np.ndarray:
    """(origins, destinations, periods) demand multipliers in the engine's order."""
    at = [dests.index(d) for d in engine_dests]
    return day.level[:, None, :] * day.split[:, at, None]
