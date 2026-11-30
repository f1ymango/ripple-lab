"""Hand-derived answers for the dynamic route-choice tests (R1).

Computed from the triangular fundamental diagram and the definition of each
travel-time estimator, never from a simulation, so the tests can compare the
engine with them. Derivations in docs/route-choice-r1.md.

Setting: a link of length ``L`` km and ``lanes`` lanes ends at a one-lane
bottleneck discharging ``q`` veh/h. In steady state the link holds a queue of
length ``x`` km at its downstream end (density on the congested branch at flow
``q``) and free flow at the same ``q`` upstream. Dynamic user optimum (DUO)
routing equalises *estimated* route times, so the queue settles where the
estimated link time reaches its target; the time drivers really spend there
follows from the same profile.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class Diagram:
    """Triangular diagram per lane: free speed (km/h), capacity (veh/h), jam density (veh/km)."""

    u: float = 100.0
    capacity: float = 1800.0
    jam: float = 150.0

    @property
    def w(self) -> float:  # backward wave speed, km/h
        return self.capacity / (self.jam - self.capacity / self.u)


def _profile(L: float, lanes: int, x: float, q: float, fd: Diagram):
    kq = lanes * fd.jam - q / fd.w  # queue density at flow q (veh/km, whole link)
    kf = q / fd.u  # free-flow density at flow q
    return kf, kq


def estimated_time(L: float, lanes: int, x: float, q: float, method: str = "avg_density",
                   n_segments: int = 10, fd: Diagram = Diagram()) -> float:
    """UNsim's instantaneous link time (s) for that profile.

    ``avg_density``: one average density for the link, through the diagram.
    ``multipoint``: the same on ``n_segments`` equal segments, summed.
    """
    kf, kq = _profile(L, lanes, x, q, fd)
    kap, kst = lanes * fd.jam, lanes * fd.capacity / fd.u

    def seg(a: float, b: float) -> float:
        free = max(0.0, min(b, L - x) - a)
        k = (free * kf + (b - a - free) * kq) / (b - a)
        v = fd.u if k <= kst else fd.w * (kap - k) / k
        return (b - a) / max(min(v, fd.u), 0.01) * 3600

    if method == "avg_density":
        return seg(0.0, L)
    if method == "multipoint":
        e = np.linspace(0.0, L, n_segments + 1)
        return float(sum(seg(a, b) for a, b in zip(e[:-1], e[1:])))
    raise ValueError(method)


def true_time(L: float, lanes: int, x: float, q: float, fd: Diagram = Diagram()) -> float:
    """Time (s) a vehicle really spends on the link with that queue."""
    _, kq = _profile(L, lanes, x, q, fd)
    return ((L - x) / fd.u + x * kq / q) * 3600


def vehicles(L: float, lanes: int, x: float, q: float, fd: Diagram = Diagram()) -> float:
    kf, kq = _profile(L, lanes, x, q, fd)
    return (L - x) * kf + x * kq


def equilibrium_queue(L: float, lanes: int, q: float, target_s: float, method: str,
                      fd: Diagram = Diagram()) -> dict:
    """The queue at which the estimated link time equals ``target_s``."""
    free = L / fd.u * 3600
    if target_s <= free:
        x = 0.0
    else:
        x = brentq(lambda x: estimated_time(L, lanes, x, q, method, fd=fd) - target_s, 1e-9, L - 1e-9)
    return {"queue_km": x, "vehicles": vehicles(L, lanes, x, q, fd), "true_time_s": true_time(L, lanes, x, q, fd),
            "true_delay_s": true_time(L, lanes, x, q, fd) - free}


def two_routes(q: float = 2700.0, c1: float = 1800.0, fd: Diagram = Diagram()) -> dict:
    """T1 (scenarios/two_routes.json): route 1 = a1 (3 km, 2 lanes) + b1 (1 km,
    1 lane, the bottleneck); route 2 = a2 (5 km) + b2 (1 km), 2 lanes, no
    bottleneck. Demand q > c1, so route 2 carries q - c1 and the queue on a1
    makes route 1's estimated time equal route 2's."""
    t_b1 = 1.0 / fd.u * 3600
    t2 = 6.0 / fd.u * 3600
    out = {"route2_veh_h": q - c1, "route1_veh_h": c1, "point_queue_delay_s": t2 - 4.0 / fd.u * 3600}
    for m in ("avg_density", "multipoint"):
        eq = equilibrium_queue(3.0, 2, c1, t2 - t_b1, m, fd)
        out[m] = {**eq, "route1_minus_route2_s": eq["true_time_s"] + t_b1 - t2}
    return out


def braess(q: float = 2700.0, c: float = 1800.0, fd: Diagram = Diagram()) -> dict:
    """T3 (scenarios/braess_dynamic.json): S-A1 (2 km, 2 lanes) + A1-A (0.5 km,
    1 lane) is one bottleneck route section, B-B1 (2 km) + B1-E (0.5 km, 1 lane)
    the other; A-E and S-B are 6 km; the bridge A-B is 0.5 km.
    Every trip also crosses the 1 km entry link ``in`` (36 s, shared by all
    routes), which is included in the trip times.

    Without the bridge each route carries q/2 < c and nobody queues. With it,
    for c < q <= 2c, the steady state uses all three routes: both bottlenecks
    run at c, the bridge carries 2c - q, the outer routes q - c each, and the
    queue delays equalise the routes: d = T - t_SA - t_AB at both bottlenecks.
    Point-queue costs: t_SA + T without the bridge, 2T - t_AB with it.
    """
    km = lambda d: d / fd.u * 3600  # noqa: E731
    t_in, t_sa, t_t, t_ab = km(1.0), km(2.5), km(6.0), km(0.5)
    d = t_t - t_sa - t_ab
    out = {"no_bridge_s": t_in + t_sa + t_t, "bridge_point_queue_s": t_in + 2 * t_t - t_ab, "queue_delay_s": d,
           "bridge_veh_h": 2 * c - q, "outer_veh_h": q - c}
    for m in ("avg_density", "multipoint"):
        eq = equilibrium_queue(2.0, 2, c, km(2.0) + d, m, fd)
        # every route crosses exactly one queued section once (outer routes) or
        # both (bridge route); at equilibrium the three routes cost the same in
        # estimated time, and the real time on a queued section is true_time
        extra = eq["true_time_s"] - (km(2.0) + d)  # real minus estimated, per queued section
        out[m] = {**eq, "outer_true_s": t_in + 2 * t_t - t_ab + extra,
                  "bridge_true_s": t_in + 2 * t_t - t_ab + 2 * extra}
        out[m]["mean_true_s"] = (2 * (q - c) * out[m]["outer_true_s"] + (2 * c - q) * out[m]["bridge_true_s"]) / q
    return out
