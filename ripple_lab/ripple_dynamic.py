"""Ripple map v1: what each lever does, instantly and after drivers re-route.

Dynamic counterpart of :mod:`ripple_lab.ripple` (static equilibrium; E0).
Design, known answers and tolerances: docs/ripple-map-v1.md.

For each lever (one at a time) on a scenario:

* **adapted**: the perturbed scenario with its own route choice;
* **instant**: the baseline run's route trees (next link per node,
  destination and route-update period) replayed, so every driver makes the
  baseline's choice at every node and time. In fixed-split scenarios the two
  modes are the same run.

Each mode gives ΔJ (total time spent, including waiting to enter), a
footprint (per link and 5-minute bin, the change in vehicle-time), reach and
lag, and the flags (sign flip, out of area, paradox).

Levers: ``("lane-1", link)`` one lane closed, ``("lane+1", link)`` one lane
added, ``("close", link)`` link removed (adapted only), ``("lane-1@30",
link)`` one lane closed from minute 30.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np

from . import scenario as spec
from .engine_unsim import Engine

BIN_MIN = 5
FOOT_ABS = 2.0  # veh-h: footprint threshold, absolute
FOOT_REL = 0.05  # and relative to |ΔJ|
LAG_BIN = 0.5  # veh-h in one bin: when a link starts to feel the lever
FLIP_ABS, FLIP_REL = 2.0, 0.02  # sign-flip: both effects above max(abs, rel * J)
NAIVE = {"lane-1": +1, "lane-1@30": +1, "close": +1, "lane+1": -1}
ENTRY = "entry"  # pseudo-link: vehicles waiting to enter at origins
NEAR_CAP = 0.85  # v1.1 "verify" flag: lever link's peak 5-minute flow / capacity
CAP_LEVERS = ("lane-1", "lane+1", "lane-1@30")


# ---------------------------------------------------------------- levers
def perturb(sc: dict, lever: tuple[str, str]) -> dict:
    """The scenario with one lever applied."""
    kind, link_id = lever
    sc = copy.deepcopy(sc)
    link = next(l for l in sc["link"] if l["link_id"] == link_id)
    if kind in ("lane-1", "lane-1@30"):
        if int(link.get("lanes", 1)) < 2:
            raise ValueError(f"{lever}: needs at least two lanes")
        sc.setdefault("events", []).append({
            "type": "lane_closure", "link_id": link_id, "start_lr": 0, "end_lr": float(link["length"]) * 1000,
            "start_min": 30 if kind == "lane-1@30" else 0, "end_min": 100000, "lanes_open": int(link["lanes"]) - 1,
            "rpl_side": "left"})
    elif kind == "lane+1":
        link["lanes"] = int(link.get("lanes", 1)) + 1
    elif kind == "close":
        sc["link"] = [l for l in sc["link"] if l["link_id"] != link_id]
        b = sc["behaviour"]
        if b.get("splits"):
            b["splits"] = [s for s in b["splits"] if link_id not in (s["from_link_id"], s["to_link_id"])]
    else:
        raise ValueError(kind)
    spec.validate(sc)
    return sc


def lever_start_min(lever) -> float:
    return 30.0 if lever[0] == "lane-1@30" else 0.0


# ---------------------------------------------------------------- engine with recorded / replayed route trees
class _TreeEngine(Engine):
    """An Engine whose DUO route trees are recorded (``record`` dict) or
    replayed (``replay`` dict), keyed by route-update period."""

    def __init__(self, sc, record: dict | None = None, replay: dict | None = None, **kw):
        self._record, self._replay = record, replay
        super().__init__(sc, **kw)

    def world(self):
        W = super().world()
        if self.route_choice == "fix" or (self._record is None and self._replay is None):
            return W
        every = self.route_update_steps
        if self._replay is not None:
            replay = self._replay

            def trees(t_seconds):
                period = int(W.T) // every
                return replay[min(period, max(replay))]
            W._duo_shortest_trees = trees
        else:
            kept, record = W._duo_shortest_trees, self._record

            def trees(t_seconds):
                out = kept(t_seconds)
                record.setdefault(int(W.T) // every, copy.deepcopy(out))
                return out
            W._duo_shortest_trees = trees
        return W


# ---------------------------------------------------------------- measures
def link_minutes(run, sc) -> dict[str, np.ndarray]:
    """Vehicle-hours per minute on each scenario link, plus waiting to enter."""
    e = run.engine
    n = int(round(60 / e.dt))
    m = e.tsize // n
    out = {}
    for l in sc["link"]:
        pcs = e.pieces[l["link_id"]]
        occ = sum(run.occupancy[e.index[p.name]] for p in pcs)  # vehicles at the start of each step
        out[l["link_id"]] = occ[: m * n].reshape(m, n).sum(axis=1) * e.dt / 3600
    q = run.origin_queue.sum(axis=0)
    out[ENTRY] = q[: m * n].reshape(m, n).sum(axis=1) * e.dt / 3600
    return out


def bins(x: np.ndarray, width: int = BIN_MIN) -> np.ndarray:
    k = int(math.ceil(len(x) / width))
    return np.array([x[i * width:(i + 1) * width].sum() for i in range(k)])


@dataclass
class ModeEffect:
    dJ: float | None  # veh-h; None when blocked
    footprint: dict[str, float] = field(default_factory=dict)  # link -> Δ veh-h over the horizon
    lag_min: dict[str, float] = field(default_factory=dict)  # touched link -> minutes after the lever starts
    reach_km: float = 0.0
    out_of_area_share: float = 0.0
    note: str = ""


def footprint(base: dict, pert: dict, dJ: float) -> dict[str, float]:
    thr = max(FOOT_ABS, FOOT_REL * abs(dJ))
    out = {}
    for k in base.keys() | pert.keys():
        d = float(pert.get(k, np.zeros(1)).sum() - base.get(k, np.zeros(1)).sum())
        if abs(d) > thr:
            out[k] = d
    return dict(sorted(out.items(), key=lambda kv: -abs(kv[1])))


def lags(base: dict, pert: dict, foot: dict, start_min: float) -> dict[str, float]:
    out = {}
    for k in foot:
        b, p = base.get(k), pert.get(k)
        n = max(len(b) if b is not None else 0, len(p) if p is not None else 0)
        b = np.zeros(n) if b is None else np.pad(b, (0, n - len(b)))
        p = np.zeros(n) if p is None else np.pad(p, (0, n - len(p)))
        d = np.abs(bins(p - b))
        hit = np.nonzero(d >= LAG_BIN)[0]
        if len(hit):
            out[k] = max(0.0, hit[0] * BIN_MIN - start_min)
    return out


def distances(sc: dict, link_id: str) -> dict[str, float]:
    """Distance (km, along links in either direction) from a link's end nodes
    to each link's nearest end node; 0 for the link itself and its neighbours."""
    adj: dict[str, list[tuple[str, float]]] = {}
    for l in sc["link"]:
        a, b, L = l["from_node_id"], l["to_node_id"], float(l["length"])
        adj.setdefault(a, []).append((b, L))
        adj.setdefault(b, []).append((a, L))
    lk = next((l for l in sc["link"] if l["link_id"] == link_id), None)
    src = [lk["from_node_id"], lk["to_node_id"]] if lk else []
    dist = {n: math.inf for n in adj}
    import heapq

    heap = [(0.0, n) for n in src]
    for n in src:
        dist[n] = 0.0
    while heap:
        d, n = heapq.heappop(heap)
        if d > dist[n]:
            continue
        for m, L in adj[n]:
            if d + L < dist[m]:
                dist[m] = d + L
                heapq.heappush(heap, (d + L, m))
    return {l["link_id"]: min(dist[l["from_node_id"]], dist[l["to_node_id"]]) for l in sc["link"]}


def adjacent(sc: dict, link_id: str) -> set[str]:
    lk = next((l for l in sc["link"] if l["link_id"] == link_id), None)
    if lk is None:
        return {link_id}
    ends = {lk["from_node_id"], lk["to_node_id"]}
    return {l["link_id"] for l in sc["link"] if {l["from_node_id"], l["to_node_id"]} & ends} | {link_id}


def describe(sc, lever, base_minutes, pert_minutes, J_base, J_pert) -> ModeEffect:
    dJ = J_pert - J_base
    foot = footprint(base_minutes, pert_minutes, dJ)
    dist = distances(sc, lever[1])
    reach = max([dist.get(k, 0.0) for k in foot if k != ENTRY] + [0.0])
    area = adjacent(sc, lever[1])
    pos = {k: v for k, v in foot.items() if v > 0}
    total = sum(pos.values())
    outside = sum(v for k, v in pos.items() if k not in area)
    # lag over every link the lever touches (|Δ| above the absolute threshold),
    # not only the footprint: with a large ΔJ the relative threshold drops
    # short links whose timing still matters
    touched = {k for k in base_minutes.keys() | pert_minutes.keys()
               if abs(float(pert_minutes.get(k, np.zeros(1)).sum() - base_minutes.get(k, np.zeros(1)).sum())) > FOOT_ABS}
    return ModeEffect(dJ, foot, lags(base_minutes, pert_minutes, touched, lever_start_min(lever)), reach,
                      outside / total if total > 0 else 0.0)


@dataclass
class LeverEffect:
    lever: tuple[str, str]
    instant: ModeEffect
    adapted: ModeEffect
    near_capacity: float | None = None  # v1.1: baseline peak 5-min flow / tighter capacity (capacity levers)

    def verify(self, mode: str) -> bool:
        """v1.1 low-confidence flag: UNsim sees (almost) no effect, but the
        lever's link runs near the capacity it has with or without the lever,
        where lane changing (not in the link model) matters."""
        eff = getattr(self, mode)
        return bool(self.near_capacity is not None and eff.dJ is not None and abs(eff.dJ) <= FOOT_ABS
                    and self.near_capacity >= NEAR_CAP)

    @property
    def flags(self) -> dict[str, bool]:
        a, i = self.adapted.dJ, self.instant.dJ
        return {"sign_flip": bool(a is not None and i is not None and np.sign(a) != np.sign(i)
                                  and min(abs(a), abs(i)) > self.threshold),
                "out_of_area": self.adapted.out_of_area_share > 0.5,
                "paradox": bool(a is not None and abs(a) > self.threshold
                                and np.sign(a) == -NAIVE[self.lever[0]])}

    threshold: float = FLIP_ABS


# ---------------------------------------------------------------- the map
@dataclass
class RippleMap:
    scenario: str
    J_base: float
    levers: list[LeverEffect]

    def table(self) -> list[dict]:
        rows = []
        for x in self.levers:
            rows.append({"lever": f"{x.lever[0]} {x.lever[1]}", "instant_dJ": x.instant.dJ,
                         "adapted_dJ": x.adapted.dJ, "reach_km": x.adapted.reach_km,
                         "footprint": list(x.adapted.footprint), **x.flags})
        return rows


def unsim_run(sc, record=None, replay=None, drop: bool = False):
    """One UNsim run. ``drop``: the LTM capacity drop of the scenario's
    physics (JAX path), for fixed-split scenarios only; with a zero drop the
    Python path is used (the same run, R2)."""
    e = _TreeEngine(sc, record=record, replay=replay)
    if drop and e.capacity_drop > 0:
        if e.route_choice != "fix":
            raise ValueError("ripple map: route trees are replayed on the Python path, which has no LTM drop")
        return e.run(drop="ltm")
    return e.run()


def near_capacity(run, sc, psc, lever, drop: bool) -> float | None:
    """Peak 5-minute inflow of the lever link's pieces in the baseline run,
    over the tighter of the link's capacities with and without the lever
    (lanes x per-lane capacity, closure capacity under a closure)."""
    if lever[0] not in CAP_LEVERS:
        return None
    e = run.engine
    pe = _TreeEngine(psc)
    use_drop = drop and e.capacity_drop > 0
    n = int(round(300 / e.dt))
    worst = 0.0
    for pc in e.pieces[lever[1]]:
        q = np.diff(run.arr[e.index[pc.name]]) / e.dt * 3600
        m = len(q) // n
        peak = float(q[: m * n].reshape(m, n).mean(axis=1).max()) if m else 0.0
        caps = [pc.lanes * pc.lane_capacity]
        pp = pe.piece_of[pc.name]
        closed = [lanes for name, _, _, lanes in pe.closures if name == pc.name]
        if closed:
            k = min(closed)
            caps.append(k * pe.closed_lane_capacity(pp, k, use_drop))
        else:
            caps.append(pp.lanes * pp.lane_capacity)
        worst = max(worst, peak / min(caps))
    return worst


def ripple_map(sc: dict, levers: list[tuple[str, str]], name: str = "", drop: bool = False) -> RippleMap:
    """Ripple map on UNsim. v1: Python path, no capacity drop. v1.1:
    ``drop=True`` (the scenario's LTM drop, fixed splits) and the
    ``near_capacity`` measure behind the "verify" flag."""
    trees: dict = {}
    base = unsim_run(sc, record=trees, drop=drop)
    J0 = base.metrics["total_time_spent_veh_h"]
    m0 = link_minutes(base, sc)
    fixed = sc["behaviour"]["model"] == "fixed_splits"
    out = []
    for lever in levers:
        psc = perturb(sc, lever)
        ra = unsim_run(psc, drop=drop)
        adapted = describe(sc, lever, m0, link_minutes(ra, psc), J0, ra.metrics["total_time_spent_veh_h"])
        if fixed:
            instant = adapted
        elif lever[0] == "close":
            instant = ModeEffect(None, note="blocked: held routes use the removed link")
        else:
            ri = unsim_run(psc, replay=trees, drop=drop)
            instant = describe(sc, lever, m0, link_minutes(ri, psc), J0, ri.metrics["total_time_spent_veh_h"])
        eff = LeverEffect(lever, instant, adapted, near_capacity(base, sc, psc, lever, drop))
        eff.threshold = max(FLIP_ABS, FLIP_REL * J0)
        out.append(eff)
    return RippleMap(name or sc.get("name", ""), J0, out)
