"""Traffic signals: the signal state machine the engine runs, and the
reference signal controllers (fixed-time, actuated, max-pressure).

Plan and literature: docs/signals-literature-and-plan.md.

A signal lever (scenario spec v0.2) serves the incoming links of one node in
stages (approach-based phasing: every movement from an incoming link moves in
the same stage). The engine turns the active stage into per-step outflow
capacities: a stage's links discharge at their capacity (the saturation flow)
on green and not at all on red or during the intergreen.

Who decides what:

* The **engine** keeps the physics of switching (:class:`SignalState`): a
  stage keeps green for at least its minimum green, and every switch passes
  through ``intergreen_s`` of all-red. It never ends a green on its own.
* A **controller** is called with an :class:`~ripple_lab.engine_unsim.Observation`
  and returns, per signal lever, the stage it wants (an int). It owns timing
  choices such as cycle, splits, gap-out and maximum green.

Controllers here keep their own state, so make a new one per run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class SignalSpec:
    lever_id: str
    node_id: str
    stages: tuple[tuple[str, ...], ...]  # scenario link ids with right of way, per stage
    intergreen: int  # steps of all-red at every switch
    min_green: int  # steps
    max_green: int | None  # steps (used by controllers that honour it)
    dt: float

    @classmethod
    def from_lever(cls, lever: dict, dt: float) -> "SignalSpec":
        def steps(key, default=None):
            if key not in lever:
                return default
            k = float(lever[key]) / dt
            if abs(k - round(k)) > 1e-9:
                raise ValueError(f"signal {lever['lever_id']!r}: {key} must be a whole number of {dt:g} s steps")
            return int(round(k))

        return cls(lever["lever_id"], lever["node_id"], tuple(tuple(s["link_ids"]) for s in lever["stages"]),
                   steps("intergreen_s"), steps("min_green_s"), steps("max_green_s"), float(dt))


@dataclass
class SignalState:
    """Where one signal is: green on ``stage``, or in the intergreen towards
    ``target``; ``count`` steps spent in the current state."""

    stage: int = 0
    inter: bool = False
    target: int = 0
    count: int = 0

    @classmethod
    def start(cls, spec: SignalSpec, stage: int = 0) -> "SignalState":
        return cls(stage, False, stage, spec.min_green)  # free to switch at once

    def step(self, spec: SignalSpec, request: int | None) -> int | None:
        """Advance one step under ``request``; returns the stage green during
        this step, or None in the intergreen."""
        if self.inter and self.count >= spec.intergreen:
            self.stage, self.inter, self.count = self.target, False, 0
        if (not self.inter and request is not None and request != self.stage
                and self.count >= spec.min_green):
            self.inter, self.target, self.count = True, int(request), 0
            if spec.intergreen == 0:
                self.stage, self.inter = self.target, False
        green = None if self.inter else self.stage
        self.count += 1
        return green

    def green_elapsed(self) -> int:
        """Steps of the current green so far (0 in the intergreen)."""
        return 0 if self.inter else self.count


# --------------------------------------------------------------------------- helpers
def webster_greens(flow_ratios: list[float], cycle_s: float, intergreen_s: float) -> list[float]:
    """Effective greens (s) in proportion to the stages' critical flow ratios
    y_i = v_i / s_i, after the lost time (one intergreen per stage) is taken
    out of the cycle (Webster, 1958)."""
    y = np.asarray(flow_ratios, float)
    g = cycle_s - len(y) * intergreen_s
    if g <= 0 or y.sum() <= 0:
        raise ValueError("no green time left, or no flow")
    return list(g * y / y.sum())


def stop_line_flow_ratio(engine, link_id: str, flow_veh_h: float) -> float:
    """v / s for an approach: flow over the link's saturation flow (its capacity)."""
    pc = engine.pieces[link_id][-1]
    return flow_veh_h / (pc.lanes * pc.lane_capacity)


# --------------------------------------------------------------------------- controllers
class FixedTime:
    """Pre-timed plan: stage k green for greens_s[k] seconds, in order, each
    switch followed by the signal's intergreen; cycle = sum(greens) +
    stages x intergreen. ``plans``: lever_id -> list of greens (s);
    ``offsets_s`` optional per lever."""

    def __init__(self, engine, plans: dict[str, list[float]], offsets_s: dict[str, float] | None = None):
        self.slots = {}
        for lv, greens in plans.items():
            spec = engine.signals[lv]
            if len(greens) != len(spec.stages):
                raise ValueError(f"{lv}: one green per stage")
            for g in greens:
                if g * 1.0 / spec.dt < spec.min_green - 1e-9:
                    raise ValueError(f"{lv}: green {g} s is below the minimum green")
            ig = spec.intergreen * spec.dt
            ends = np.cumsum([g + ig for g in greens])
            self.slots[lv] = (ends, float(ends[-1]), (offsets_s or {}).get(lv, 0.0), [float(g) for g in greens])

    def cycle_s(self, lever_id: str) -> float:
        return self.slots[lever_id][1]

    def __call__(self, obs) -> dict[str, int]:
        out = {}
        for lv, (ends, cycle, offset, greens) in self.slots.items():
            p = (obs.t_s - offset) % cycle
            # request stage k from the start of its slot until its green ends;
            # then the next stage (the engine inserts the intergreen)
            start = 0.0
            for k, end in enumerate(ends):
                if p < start + greens[k] - 1e-9:
                    out[lv] = k
                    break
                if p < end - 1e-9:
                    out[lv] = (k + 1) % len(ends)
                    break
                start = end
        return out


class Actuated:
    """Fully actuated, fixed stage order with skipping. After the minimum
    green a stage gaps out when its approaches' stop-line queues are cleared
    (at most ``queue_veh`` each) and their arrival flow per lane is below
    3600 / ``passage_s`` (no follower within the passage time), or maxes out
    at ``max_green_s``. It then moves to the next stage in order that has a
    queue; with none waiting it rests in green."""

    def __init__(self, engine, max_green_s: dict, passage_s: float = 3.0, queue_veh: float = 0.5):
        """``max_green_s``: lever_id -> seconds, or a list with one value per stage."""
        self.e, self.max_green, self.passage, self.qmin = engine, max_green_s, passage_s, queue_veh

    def _waiting(self, obs, links) -> bool:
        return any(obs.link_queue[l] > self.qmin for l in links)

    def _gapped(self, obs, links) -> bool:
        for l in links:
            lanes = self.e.pieces[l][-1].lanes
            if obs.link_queue[l] > self.qmin or obs.link_arrival[l] / lanes >= 3600.0 / self.passage:
                return False
        return True

    def __call__(self, obs) -> dict[str, int]:
        out = {}
        for lv, spec in self.e.signals.items():
            stage, inter, elapsed_s = obs.signals[lv]
            if inter:
                continue
            n = len(spec.stages)
            mg = self.max_green[lv]
            mg = mg[stage] if isinstance(mg, (list, tuple)) else mg
            done = elapsed_s >= mg - 1e-9 or (
                elapsed_s >= spec.min_green * spec.dt - 1e-9 and self._gapped(obs, spec.stages[stage]))
            if not done:
                out[lv] = stage
                continue
            nxt = next((k for k in [(stage + j) % n for j in range(1, n)] if self._waiting(obs, spec.stages[k])),
                       None)
            out[lv] = stage if nxt is None else nxt
        return out


class MaxPressure:
    """Max-pressure after Kouvelas, Lioris, Fayazi and Varaiya (2014).

    Link pressure p_l = s_l (x_l / x_l,max - sum_m r_lm x_m / x_m,max) with
    x the stop-line queue, x_max the link's storage, s the saturation flow and
    r the fixed turning fractions; exit links (to a sink) count as empty.
    ``normalised=False`` drops the storage normalisation (Varaiya's queue
    differences). Stage pressure: the positive part of the sum over its links.
    ``origin_queues=True`` adds, on an entry link, the vehicles waiting at
    its origin (the unbounded entry point queue of Varaiya's model; without
    it a link's queue cannot exceed its storage).

    * ``mode="switch"`` (their MP1): every ``interval_s`` activate the stage
      with the highest pressure (ties keep the current stage).
    * ``mode="split"`` (their MP2): once per cycle of ``cycle_s``, split the
      cycle's green after intergreens and minimum greens in proportion to
      the stage pressures, then run that plan for the cycle.
    """

    def __init__(self, engine, mode: str = "switch", interval_s: float = 31.0, cycle_s: float = 62.0,
                 normalised: bool = True, origin_queues: bool = False):
        if mode not in ("switch", "split"):
            raise ValueError(mode)
        self.e, self.mode, self.interval, self.cycle, self.norm = engine, mode, interval_s, cycle_s, normalised
        self.origin_queues = origin_queues
        origins = set(engine.origin_nodes)
        self.origin_of = {l: engine.links[l]["from_node_id"] for l in engine.road_links
                          if engine.links[l]["from_node_id"] in origins}
        self.next_t = 0.0
        self.choice: dict[str, int] = {}
        self.plan: FixedTime | None = None
        self.last_share: dict[str, np.ndarray] = {}
        self.plan_t0 = 0.0
        outs = {}
        for l in engine.sc["link"]:
            outs.setdefault(l["from_node_id"], []).append(l["link_id"])
        self.downstream = {l["link_id"]: [m for m in outs.get(l["to_node_id"], [])]
                           for l in engine.sc["link"]}

    def link_pressure(self, obs, l: str) -> float:
        e = self.e
        pc = e.pieces[l][-1]
        s = pc.lanes * pc.lane_capacity
        scale = (lambda m: e.link_storage[m]) if self.norm else (lambda m: 1.0)
        down = sum(e.turn.get((l, m), 0.0) * obs.link_queue[m] / scale(m) for m in self.downstream[l])
        x = obs.link_queue[l]
        if self.origin_queues and l in self.origin_of:
            x += obs.origin_queue.get(self.origin_of[l], 0.0)
        return s * (x / scale(l) - down)

    def stage_pressures(self, obs, lv: str) -> list[float]:
        return [max(0.0, sum(self.link_pressure(obs, l) for l in links)) for links in self.e.signals[lv].stages]

    def __call__(self, obs) -> dict[str, int]:
        t = obs.t_s
        if self.mode == "switch":
            if t >= self.next_t - 1e-9:
                for lv in self.e.signals:
                    p = self.stage_pressures(obs, lv)
                    cur = obs.signals[lv][0]
                    best = int(np.argmax(p))
                    self.choice[lv] = cur if p[cur] >= p[best] else best
                self.next_t = t + self.interval
            return dict(self.choice)
        if self.plan is None or t >= self.next_t - 1e-9:
            plans = {}
            for lv, spec in self.e.signals.items():
                n = len(spec.stages)
                gmin = spec.min_green * spec.dt
                free = self.cycle - n * spec.intergreen * spec.dt - n * gmin
                p = np.array(self.stage_pressures(obs, lv))
                # no pressure anywhere: keep the last cycle's split (equal at the start)
                share = p / p.sum() if p.sum() > 0 else self.last_share.get(lv, np.full(n, 1.0 / n))
                self.last_share[lv] = share
                g = gmin + free * share
                # whole steps that still add up to the cycle
                g = np.floor(g / spec.dt) * spec.dt
                g[int(np.argmax(share))] += self.cycle - n * spec.intergreen * spec.dt - g.sum()
                plans[lv] = list(g)
            self.plan, self.plan_t0, self.next_t = FixedTime(self.e, plans, {lv: t for lv in plans}), t, t + self.cycle
        return self.plan(obs)


class HoldStage:
    """Requests a fixed stage per signal (for tests)."""

    def __init__(self, stages: dict[str, int]):
        self.stages = stages

    def __call__(self, obs) -> dict[str, int]:
        return dict(self.stages)


# --------------------------------------------------------------------------- analysis
def growth_ratio(run, t0_min: float, t1_min: float, entry_veh_h: float) -> float:
    """Least-squares slope of vehicles in the system (links and origin
    queues) over [t0, t1), in veh/h, divided by the total entry flow. The
    declared stability rule: >= 0.05 unstable, <= 0.01 stable."""
    e = run.engine
    k0, k1 = int(round(60 * t0_min / e.dt)), int(round(60 * t1_min / e.dt))
    n = run.occupancy[:, k0:k1].sum(axis=0) + run.origin_queue[:, k0:k1].sum(axis=0)
    t_h = np.arange(k0, k1) * e.dt / 3600
    slope = float(np.polyfit(t_h, n, 1)[0])
    return slope / entry_veh_h


def stability(ratio: float) -> str:
    return "unstable" if ratio >= 0.05 else ("stable" if ratio <= 0.01 else "undecided")


# --------------------------------------------------------------------------- static plans
def static_link_flows(engine, t0_min: float, t1_min: float) -> dict[str, float]:
    """Mean link flows (veh/h) over a demand window, propagating each origin's
    mean rate through the fixed turning fractions (no queueing)."""
    entry: dict[str, float] = {}
    k0, k1 = int(round(60 * t0_min / engine.dt)), int(round(60 * t1_min / engine.dt))
    for o, _, rate in engine.origins:
        (first,) = [l for l in engine.road_links if engine.links[l]["from_node_id"] == o]
        entry[first] = entry.get(first, 0.0) + float(rate[k0:k1].mean() * 3600)
    flows = {l: entry.get(l, 0.0) for l in engine.road_links}
    for _ in range(200):  # through-dominated turns: converges geometrically
        new = {l: entry.get(l, 0.0) for l in engine.road_links}
        for (i, o), f in engine.turn.items():
            if o in new:
                new[o] += f * flows[i]
        if max(abs(new[l] - flows[l]) for l in flows) < 1e-9:
            return new
        flows = new
    return flows


def stage_flow_ratios(engine, flows: dict[str, float], lever_id: str) -> list[float]:
    """Critical flow ratio per stage: the largest v/s among its approaches."""
    return [max(stop_line_flow_ratio(engine, l, flows[l]) for l in links) for links in engine.signals[lever_id].stages]


def webster_plan(engine, flows: dict[str, float], cycle_s: float) -> dict[str, list[float]]:
    """Fixed-time plan for every signal: a common cycle, greens by Webster's
    split of the critical flow ratios, whole steps, at least the minimum green."""
    plans = {}
    for lv, spec in engine.signals.items():
        n, ig, gmin = len(spec.stages), spec.intergreen * spec.dt, spec.min_green * spec.dt
        g = np.array(webster_greens(stage_flow_ratios(engine, flows, lv), cycle_s, ig))
        g = np.maximum(np.floor(g / spec.dt) * spec.dt, gmin)
        g[int(np.argmax(g))] += cycle_s - n * ig - g.sum()
        plans[lv] = [float(x) for x in g]
    return plans


def degree_of_saturation(engine, flows: dict[str, float], cycle_s: float) -> dict[str, float]:
    """Per signal: X = Y C / (C - L), Y the sum of critical flow ratios and L
    the lost time (one intergreen per stage)."""
    out = {}
    for lv, spec in engine.signals.items():
        y = sum(stage_flow_ratios(engine, flows, lv))
        lost = len(spec.stages) * spec.intergreen * spec.dt
        out[lv] = y * cycle_s / (cycle_s - lost)
    return out
