"""UNsim engine: run Ripple scenario files on UNsim (Seo, 2026).

UNsim is a link transmission model (LTM) in Python and JAX with automatic
differentiation, merge and diverge node models, an incremental node model for
general junctions, and dynamic route choice (https://github.com/toruseo/UNsim,
Apache 2.0). Ripple Lab builds its Phase 1 engine on it (roadmap decision 6;
evidence in docs/engine-spike-s1.md). All UNsim access goes through this
module, so the rest of the lab does not depend on UNsim's API.

What the converter does with a scenario (spec v0.1):

* ``freeway`` and ``road`` links are split into pieces of
  ``physics.cell_length`` km when it is given (otherwise kept whole), so
  states can be read per piece and events can cover part of a link.
* ``on_ramp`` and ``off_ramp`` links are point elements, as in the corridor
  engine: a one-step stub with the ramp's capacity. Only vehicles waiting
  beyond the one-step traversal count as ramp queue.
* ``fixed_splits`` behaviour sets diverge ratios; the remaining share goes to
  the one other outgoing link.
* ``lane_closure`` events and ``ramp_meter`` levers become per-step link
  capacities. Speed-limit levers are listed but not yet supported.

Two ways to run:

* :meth:`Engine.run` steps UNsim's pure-Python model one time step at a time,
  so controllers (e.g. ALINEA) can act in the loop.
* :meth:`Engine.jax` returns a :class:`JaxModel`: total time spent as a
  differentiable function of the meter plan, using UNsim's JAX step function
  with per-step capacities. This uses private UNsim names (``ScanCarry``,
  ``_make_fake_state``, ``_reconstruct_state``); UNsim is pinned to 0.16.0.

Not yet modelled: capacity drop (the LTM needs its own model, after van der Gun
et al., 2017; ``ctm_drop`` reproduces the corridor engine's rule for
comparison only, and creates a ghost queue), speed limits, signals, dynamic
route choice from scenario files.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .corridor import Result, State, summarise
from .scenario import CorridorScenario, ScenarioError

INF = 1e10
RAMPS = ("on_ramp", "off_ramp")
SEP = "#"


@dataclass(frozen=True)
class Piece:
    name: str  # UNsim link name
    link_id: str  # scenario link
    k: int  # position along the scenario link
    length_km: float
    lanes: int
    lane_capacity: float  # veh/h
    free_speed: float  # km/h
    facility: str


@dataclass
class Observation:
    """What a controller sees at a control step (oracle observation)."""

    t_s: float
    lane_density: dict[str, float]  # piece name -> veh/km/lane
    ramp_waiting: dict[str, float]  # meter lever_id -> vehicles waiting
    ramp_demand: dict[str, float]  # meter lever_id -> arriving veh/h now


Controller = Callable[[Observation], dict[str, float]]  # -> meter rates, veh/h


class Engine:
    """A scenario compiled for UNsim. Build once; every run gets a fresh world."""

    def __init__(self, sc: dict, dt_s: float = 10.0, horizon_s: float | None = None):
        if sc["behaviour"]["model"] != "fixed_splits":
            raise ScenarioError("the UNsim engine reads fixed_splits for now; route choice comes with E2")
        self.sc, self.dt = sc, float(dt_s)
        phys = sc.get("physics", {})
        cell = phys.get("cell_length")
        p = phys.get("merge_priority")
        links = {l["link_id"]: l for l in sc["link"]}
        self.links = links

        # pieces and the nodes between them
        self.pieces: dict[str, list[Piece]] = {}
        for l in sc["link"]:
            ft = l.get("facility_type", "road")
            v = float(l["free_speed"])
            if ft in RAMPS:
                lengths = [v / 3.6 * self.dt / 1000]
            elif cell is None:
                lengths = [float(l["length"])]
            else:
                n = l["length"] / cell
                if abs(n - round(n)) > 1e-9 or round(n) < 1:
                    raise ScenarioError(f"link {l['link_id']!r}: length {l['length']} km is not a whole "
                                        f"number of {cell} km pieces")
                lengths = [float(cell)] * int(round(n))
            self.pieces[l["link_id"]] = [
                Piece(f"{l['link_id']}{SEP}{k}" if len(lengths) > 1 else l["link_id"], l["link_id"], k, Lk,
                      int(l.get("lanes", 1)), float(l["capacity"]), v, ft)
                for k, Lk in enumerate(lengths)]
        self.all_pieces = [pc for l in sc["link"] for pc in self.pieces[l["link_id"]]]

        out_links: dict[str, list[str]] = {n["node_id"]: [] for n in sc["node"]}
        in_links: dict[str, list[str]] = {n["node_id"]: [] for n in sc["node"]}
        for l in sc["link"]:
            out_links[l["from_node_id"]].append(l["link_id"])
            in_links[l["to_node_id"]].append(l["link_id"])

        # diverge ratios from fixed splits
        shares: dict[str, dict[str, float]] = {}
        for s in sc["behaviour"].get("splits", []):
            node = links[s["from_link_id"]]["to_node_id"]
            if s["to_link_id"] not in out_links[node]:
                raise ScenarioError(f"split {s['from_link_id']}->{s['to_link_id']}: links do not meet")
            shares.setdefault(node, {})[s["to_link_id"]] = float(s["share"])
        self.diverge: dict[str, dict[str, float]] = {}
        for node, outs in out_links.items():
            if len(outs) < 2:
                continue
            given = shares.get(node, {})
            rest = [o for o in outs if o not in given]
            if len(rest) != 1:
                raise ScenarioError(f"node {node!r}: give split shares for all but one outgoing link")
            ratio = {**given, rest[0]: 1.0 - sum(given.values())}
            if min(ratio.values()) < 0:
                raise ScenarioError(f"node {node!r}: split shares exceed 1")
            self.diverge[node] = {self.pieces[o][0].name: r for o, r in ratio.items()}

        # merge priority: mainline pieces p/(1-p) against 1 for on-ramps
        self.priority = {pc.name: (1.0 if pc.facility == "on_ramp" or p is None else p / (1 - p))
                         for pc in self.all_pieces}

        # demand, one value per step
        end_min = 0.0
        for d in sc.get("demand", []):
            end_min = max(end_min, d["profile"]["minutes"][-1] if "profile" in d else 0.0)
        horizon = horizon_s if horizon_s is not None else 60 * end_min + 2 * 3600
        self.tsize = int(round(horizon / self.dt))
        steps = np.arange(self.tsize) * self.dt / 60
        self.origins: list[tuple[str, str, np.ndarray]] = []
        for d in sc.get("demand", []):
            if "profile" in d:
                m, q = d["profile"]["minutes"], d["profile"]["veh_h"]
                rate = np.where(steps <= m[-1], np.interp(steps, m, q), 0.0)
            else:
                rate = np.full(self.tsize, float(d["veh_h"]))
            # fixed splits route the vehicles; UNsim still wants a destination per row
            dest = d.get("destination_node_id") or _sink_from(d["origin_node_id"], out_links, links)
            self.origins.append((d["origin_node_id"], dest, rate / 3600))

        # events: lane closures as (piece name, start, end, lanes open)
        self.closures = []
        for e in sc.get("events", []):
            if e["type"] != "lane_closure":
                raise ScenarioError(f"UNsim engine does not support event type {e['type']!r}")
            for pc in self.pieces_on(e):
                self.closures.append((pc.name, 60.0 * e["start_min"], 60.0 * e["end_min"], int(e["lanes_open"])))

        # levers
        self.meters: dict[str, str] = {}  # lever_id -> on-ramp piece name
        self.unsupported_levers = []
        for lever in sc.get("levers", []):
            if lever["type"] == "ramp_meter":
                l = links.get(lever["link_id"])
                if l is None or l.get("facility_type") != "on_ramp":
                    raise ScenarioError(f"ramp_meter lever must name an on-ramp link, not {lever['link_id']!r}")
                self.meters[lever["lever_id"]] = self.pieces[lever["link_id"]][0].name
            else:
                self.unsupported_levers.append(lever["lever_id"])

        self.in_links, self.out_links = in_links, out_links
        W = self.world()  # also fixes the index of every piece and origin
        self.index = {lk.name: lk.id for lk in W.LINKS}
        self.node_index = {nd.name: nd.id for nd in W.NODES}
        self.piece_of = {pc.name: pc for pc in self.all_pieces}
        self.stubs = [self.index[pc.name] for pc in self.all_pieces if pc.facility in RAMPS]
        self.roads = [self.index[pc.name] for pc in self.all_pieces if pc.facility not in RAMPS]
        self.ramp_origin_of = {lever: self.links[self.piece_of[name].link_id]["from_node_id"]
                               for lever, name in self.meters.items()}

    # ------------------------------------------------------------------ helpers
    def pieces_on(self, seg: dict) -> list[Piece]:
        link = self.links[seg["link_id"]]
        if seg.get("ref_node_id", link["from_node_id"]) != link["from_node_id"]:
            raise ScenarioError("v0.1 segments are measured from the link's from_node_id")
        out, start = [], 0.0
        a, b = seg["start_lr"] / 1000, seg["end_lr"] / 1000
        for pc in self.pieces[seg["link_id"]]:
            end = start + pc.length_km
            if start < b - 1e-9 and end > a + 1e-9:
                if a > start + 1e-9 or b < end - 1e-9:
                    raise ScenarioError(f"segment on {seg['link_id']!r} does not align with pieces")
                out.append(pc)
            start = end
        return out

    def world(self):
        """A fresh, finalised UNsim World for one run."""
        from unsim import World

        W = World(name=self.sc.get("name", ""), deltat=self.dt, tmax=self.tsize * self.dt,
                  print_mode=0, save_mode=0)
        xy = {n["node_id"]: (n.get("x_coord", 0.0), n.get("y_coord", 0.0)) for n in self.sc["node"]}
        for node, (x, y) in xy.items():
            W.addNode(node, x=x, y=y, diverge_ratio=self.diverge.get(node))
        for l in self.sc["link"]:
            pcs = self.pieces[l["link_id"]]
            (x0, y0), (x1, y1) = xy[l["from_node_id"]], xy[l["to_node_id"]]
            for k in range(1, len(pcs)):
                f = k / len(pcs)
                W.addNode(f"{l['link_id']}{SEP}n{k}", x=x0 + f * (x1 - x0), y=y0 + f * (y1 - y0))
            ends = [l["from_node_id"]] + [f"{l['link_id']}{SEP}n{k}" for k in range(1, len(pcs))] + [l["to_node_id"]]
            jam = float(l.get("rpl_jam_density", 150.0))
            for k, pc in enumerate(pcs):
                cap_l = pc.lane_capacity
                w = cap_l / (jam - cap_l / pc.free_speed)  # km/h, triangular diagram
                W.addLink(pc.name, ends[k], ends[k + 1], length=pc.length_km * 1000,
                          free_flow_speed=pc.free_speed / 3.6, capacity=pc.lanes * cap_l / 3600,
                          backward_wave_speed=w / 3.6, merge_priority=self.priority[pc.name])
        for o, dest, rate in self.origins:
            for k in np.nonzero(rate)[0]:
                W.adddemand(o, dest, t_start=k * self.dt, t_end=(k + 1) * self.dt, flow=float(rate[k]))
        W.finalize_scenario()
        for o, _, rate in self.origins:  # same values as the table, without its linear scan
            W.get_node(o).get_demand_at = (
                lambda t, r=rate, dt=self.dt: float(r[int(round(t / dt))]) if t < len(r) * dt else 0.0)
        return W

    def lanes_at(self, t: float) -> dict[str, int]:
        """Open lanes on closed pieces at time t."""
        out: dict[str, int] = {}
        for name, start, end, lanes in self.closures:
            if start <= t < end:
                out[name] = min(out.get(name, self.piece_of[name].lanes), lanes)
        return out

    # ------------------------------------------------------------------ Python mode
    def run(self, controller: Controller | None = None, control_period_s: float = 60.0,
            ctm_drop: float = 0.0) -> "Run":
        """Simulate step by step. ``controller`` returns meter rates (veh/h)
        by lever_id; meters it does not mention keep their last rate.

        ``ctm_drop``: the corridor engine's capacity-drop rule (a piece's
        inflow capacity times (1 - drop) while a road piece feeding it is over
        critical density). For comparison only: on LTM links it leaves a ghost
        queue downstream of a bottleneck (docs/engine-spike-s1.md, finding 5).
        """
        W = self.world()
        L = W.LINKS
        idx = self.index
        meter = {lever: self.piece_of[name].lanes * self.piece_of[name].lane_capacity
                 for lever, name in self.meters.items()}
        meter_rec, next_control = [], 0.0
        feeders = {}
        if ctm_drop:
            for pc in self.all_pieces:
                if pc.facility in RAMPS:
                    continue
                start = (self.links[pc.link_id]["from_node_id"] if pc.k == 0
                         else f"{pc.link_id}{SEP}n{pc.k}")
                up = [lk.id for lk in W.get_node(start).inlinks.values()
                      if self.piece_of[lk.name].facility not in RAMPS]
                feeders[idx[pc.name]] = up
        t0 = time.perf_counter()
        while W.T < self.tsize:
            T = W.T
            t = T * self.dt
            closed = self.lanes_at(t)
            for pc in self.all_pieces:
                if pc.facility in RAMPS:
                    continue
                q = (closed.get(pc.name, pc.lanes)) * pc.lane_capacity / 3600
                lk = L[idx[pc.name]]
                cap = q if pc.name in closed else INF
                lk.capacity_out = cap
                if ctm_drop and any(self._over_critical(L[u], T, closed) for u in feeders[lk.id]):
                    cap = (1 - ctm_drop) * q
                lk.capacity_in = cap
            if controller is not None and t >= next_control:
                meter.update(controller(self.observe(W, T)))
                for lever, rate in meter.items():
                    cap = self.piece_of[self.meters[lever]].lanes * self.piece_of[self.meters[lever]].lane_capacity
                    L[idx[self.meters[lever]]].capacity_out = float(np.clip(rate, 0.0, cap)) / 3600
                next_control = t + control_period_s
            meter_rec.append([meter[k] for k in self.meters])
            W.exec_simulation(duration_t=self.dt)
        seconds = time.perf_counter() - t0
        arr = np.array([lk.cum_arrival for lk in L])
        dep = np.array([lk.cum_departure for lk in L])
        hist = np.array([W.NODES[self.node_index[o]].demand_queue_history for o, _, _ in self.origins])
        queues = np.concatenate([np.zeros((len(self.origins), 1)), hist[:, :-1]], axis=1)
        return Run(self, arr, dep, queues, np.array(meter_rec).reshape(self.tsize, len(self.meters)),
                   final_queue=float(hist[:, -1].sum()), seconds=seconds)

    def _over_critical(self, lk, T: int, closed: dict) -> bool:
        pc = self.piece_of[lk.name]
        k = (lk.cum_arrival[T] - lk.cum_departure[T]) / (pc.length_km * 1000)
        q = closed.get(pc.name, pc.lanes) * pc.lane_capacity / 3600
        return k > q / (pc.free_speed / 3.6)

    def observe(self, W, T: int) -> Observation:
        L = W.LINKS
        density = {}
        for pc in self.all_pieces:
            if pc.facility in RAMPS:
                continue
            lk = L[self.index[pc.name]]
            density[pc.name] = (lk.cum_arrival[T] - lk.cum_departure[T]) / pc.length_km / pc.lanes
        waiting, demand = {}, {}
        rate_of = {o: r for o, _, r in self.origins}
        for lever, name in self.meters.items():
            lk = L[self.index[name]]
            node = W.NODES[self.node_index[self.ramp_origin_of[lever]]]
            on = lk.cum_arrival[T] - lk.cum_departure[T]
            just_in = lk.cum_arrival[T] - (lk.cum_arrival[T - 1] if T > 0 else 0.0)
            before = node.demand_queue_history[T - 1] if T > 0 else 0.0
            waiting[lever] = before + max(on - just_in, 0.0)
            r = rate_of.get(self.ramp_origin_of[lever])
            demand[lever] = float(r[T] * 3600) if r is not None else 0.0
        return Observation(T * self.dt, density, waiting, demand)

    # ------------------------------------------------------------------ JAX mode
    def jax(self, control: str = "fraction", control_period_s: float = 60.0) -> "JaxModel":
        return JaxModel(self, control, control_period_s)

    def free_flow(self) -> "Engine":
        """The same scenario with ten times the lanes everywhere and no events:
        the time the same trips would take without congestion. (Raising a
        ramp's capacity instead would break its triangular diagram.)"""
        import copy

        sc = copy.deepcopy(self.sc)
        for l in sc["link"]:
            l["lanes"] = 10 * l.get("lanes", 1)
        sc["events"] = []
        return Engine(sc, self.dt, self.tsize * self.dt)


@dataclass
class Run:
    """Cumulative counts from one run. Times in vehicle-hours."""

    engine: Engine
    arr: np.ndarray  # (links, steps + 1) cumulative arrivals per UNsim link
    dep: np.ndarray  # (links, steps + 1) cumulative departures
    origin_queue: np.ndarray  # (origins, steps) vertical queue at the start of each step
    meter_rate: np.ndarray  # (steps, meters) veh/h
    final_queue: float = 0.0
    seconds: float = 0.0
    metrics: dict = field(default_factory=dict)

    def __post_init__(self):
        e, T, h = self.engine, self.engine.tsize, self.engine.dt / 3600
        occ = self.arr[:, :T] - self.dep[:, :T]
        just_in = np.diff(np.concatenate([np.zeros((occ.shape[0], 1)), self.arr[:, :T]], axis=1), axis=1)
        self.waiting = np.maximum(occ - just_in, 0.0)  # used for stubs (point ramps)
        self.occupancy = occ
        road = float(occ[e.roads].sum() * h)
        ramps = float(self.waiting[e.stubs].sum() * h)
        origins = float(self.origin_queue.sum() * h)
        left = float(self.arr[:, T].sum() - self.dep[:, T].sum() + self.final_queue)
        self.metrics = {"total_time_spent_veh_h": road + ramps + origins, "road_veh_h": road,
                        "ramp_queue_veh_h": ramps, "origin_queue_veh_h": origins,
                        "vehicles_left_at_horizon": left}


# ---------------------------------------------------------------------- JAX model
class JaxModel:
    """Total time spent as a differentiable function of the meter plan.

    ``control="rate"``: meter rates (veh/h) per control period, a cap on the
    ramp's outflow. A rate above what the ramp holds is not binding and has a
    zero gradient, so descent from "no metering" does not move.
    ``control="fraction"``: share in [0, 1] of what the ramp could send this
    step (Reilly et al., 2015, eq. 33). Always acts, so gradients flow.
    """

    def __init__(self, engine: Engine, control: str = "fraction", control_period_s: float = 60.0):
        import jax
        import jax.numpy as jnp
        from unsim import unsim_diff as ud

        if control not in ("rate", "fraction"):
            raise ValueError(control)
        jax.config.update("jax_enable_x64", True)
        self.jnp, self.ud, self.e, self.control = jnp, ud, engine, control
        self.params, self.config = ud.world_to_jax(engine.world(), dtype="float64")
        n, T = self.config.n_links, self.config.tsize
        cap_out = np.full((n, T), INF)
        cap_in = np.full((n, T), INF)
        for name, start, end, lanes in engine.closures:
            pc = engine.piece_of[name]
            k0, k1 = int(math.ceil(start / engine.dt - 1e-9)), int(math.ceil(end / engine.dt - 1e-9))
            i = engine.index[name]
            q = lanes * pc.lane_capacity / 3600
            cap_out[i, k0:k1] = np.minimum(cap_out[i, k0:k1], q)
            cap_in[i, k0:k1] = np.minimum(cap_in[i, k0:k1], q)
        self.cap_out, self.cap_in = jnp.array(cap_out), jnp.array(cap_in)
        self.meter_rows = jnp.array([engine.index[n_] for n_ in engine.meters.values()], dtype=jnp.int32)
        self.meter_caps = np.array([engine.piece_of[n_].lanes * engine.piece_of[n_].lane_capacity
                                    for n_ in engine.meters.values()])
        self.steps_per_period = int(round(control_period_s / engine.dt))
        self.periods = int(math.ceil(T / self.steps_per_period))
        self.link_state = ud.compute_link_state(self.params, self.config)
        self.roads = jnp.array(engine.roads, dtype=jnp.int32)
        self.stubs = jnp.array(engine.stubs, dtype=jnp.int32)
        self.origin_nodes = jnp.array([engine.node_index[o] for o, _, _ in engine.origins], dtype=jnp.int32)
        self.loss = jax.jit(self._loss)
        self.loss_and_grad = jax.jit(jax.value_and_grad(self._loss))

    def no_metering(self):
        top = self.meter_caps if self.control == "rate" else np.ones(len(self.meter_caps))
        return self.jnp.tile(self.jnp.array(top)[:, None], (1, self.periods))

    def upper(self):
        return self.no_metering()[:, :1]

    def counts(self, x):
        """x: (meters, periods) rates (veh/h) or fractions -> UNsim SimState."""
        jnp, ud, cfg = self.jnp, self.ud, self.config
        import jax

        T = cfg.tsize
        per_step = jnp.repeat(x, self.steps_per_period, axis=1)[:, :T]
        cap_out = self.cap_out.at[self.meter_rows].set(per_step / 3600) if self.control == "rate" else self.cap_out
        n_dests = max(cfg.n_dests, 1)
        Wn = cfg.window_size
        z = lambda *shape: jnp.zeros(shape, dtype=cfg.dtype)  # noqa: E731
        init = ud.ScanCarry(
            cum_arrival_w=z(cfg.n_links, Wn + 1), cum_departure_w=z(cfg.n_links, Wn + 1),
            demand_queue=z(cfg.n_nodes), absorbed_count=z(cfg.n_nodes),
            cum_arrival_full=z(cfg.n_links, 1), cum_arrival_d=z(cfg.n_links, n_dests, 1),
            cum_departure_d_cur=z(cfg.n_links, n_dests), orig_out_d=z(0, n_dests),
            prev_next_link_ids=jnp.full((n_dests, cfg.n_nodes), -1, dtype=jnp.int32),
            prev_dists=jnp.full((n_dests, cfg.n_nodes), 1e15, dtype=cfg.dtype),
            prev_link_cost=z(cfg.n_links),
        )

        def step(carry, k):
            p = self.params._replace(capacity_out=cap_out[:, k], capacity_in=self.cap_in[:, k])
            if self.control == "fraction":
                ready = ud.compute_demands(cfg.window_size, ud._make_fake_state(carry, cfg),
                                           self.link_state, p, cfg)
                caps = p.capacity_out.at[self.meter_rows].set(per_step[:, k] * ready[self.meter_rows])
                p = p._replace(capacity_out=caps)
            return ud.simulation_step(carry, k, p, self.link_state, cfg)

        final, outs = jax.lax.scan(step, init, jnp.arange(T))
        return ud._reconstruct_state(final, outs, cfg)

    def _loss(self, x, left_penalty_h: float = 1.0):
        """Total time spent (veh-h), defined as in :class:`Run`, plus a charge
        per vehicle still in the network at the horizon."""
        jnp = self.jnp
        s = self.counts(x)
        T, h = self.config.tsize, self.e.dt / 3600
        occ = s.cum_arrival[:, :T] - s.cum_departure[:, :T]
        just_in = jnp.diff(jnp.concatenate([jnp.zeros((occ.shape[0], 1)), s.cum_arrival[:, :T]], axis=1), axis=1)
        waiting = jnp.maximum(occ[self.stubs] - just_in[self.stubs], 0.0)
        q = s.demand_queue_history[self.origin_nodes]
        q = jnp.concatenate([jnp.zeros((q.shape[0], 1)), q[:, :-1]], axis=1)
        tts = (occ[self.roads].sum() + waiting.sum() + q.sum()) * h
        left = (s.cum_arrival[:, T] - s.cum_departure[:, T]).sum() + s.demand_queue.sum()
        return tts + left_penalty_h * left

    def released(self, x) -> np.ndarray:
        """Flow (veh/h) each meter released per control period under plan x."""
        dep = np.array(self.counts(self.jnp.asarray(x)).cum_departure)[np.array(self.meter_rows)]
        k = self.steps_per_period
        T = (dep.shape[1] - 1) // k * k
        return (dep[:, k:T + 1:k] - dep[:, 0:T:k]) * 3600 / (k * self.e.dt)


def optimise(model: JaxModel, iterations: int = 300, lr: float | None = None, start: float = 0.99):
    """Projected Adam on the meter plan, from just below no metering (off the
    min() tie). Returns (best plan, best loss, loss history, seconds)."""
    jnp = model.jnp
    if lr is None:
        lr = 25.0 if model.control == "rate" else 0.02
    top = model.upper()
    x = model.no_metering() * start
    m = jnp.zeros_like(x)
    v = jnp.zeros_like(x)
    b1, b2, eps = 0.9, 0.999, 1e-8
    best, best_x, history = math.inf, x, []
    t0 = time.perf_counter()
    for it in range(1, iterations + 1):
        val, g = model.loss_and_grad(x)
        val = float(val)
        history.append(val)
        if val < best:
            best, best_x = val, x
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        x = jnp.clip(x - lr * (m / (1 - b1 ** it)) / (jnp.sqrt(v / (1 - b2 ** it)) + eps), 0.0, top)
    return np.array(best_x), best, history, time.perf_counter() - t0


# ---------------------------------------------------------------------- corridor bridge
class CorridorBridge:
    """Map a corridor scenario's pieces to the corridor engine's cells, ramps
    and exits, so corridor tools (ALINEA, summarise, playback) work on UNsim runs."""

    def __init__(self, engine: Engine, cs: CorridorScenario):
        self.e, self.cs = engine, cs
        c = cs.corridor
        self.cell_piece = [None] * c.n_cells
        for link_id, cells in cs.cells_of_link.items():
            for pc, cell in zip(engine.pieces[link_id], cells):
                self.cell_piece[cell] = pc.name
        if None in self.cell_piece:
            raise ScenarioError("corridor cells and UNsim pieces do not line up")
        first_cell = {engine.links[l]["from_node_id"]: cells[0] for l, cells in cs.cells_of_link.items()}
        last_cell = {engine.links[l]["to_node_id"]: cells[-1] for l, cells in cs.cells_of_link.items()}
        ramp_lever = {engine.piece_of[name].link_id: lever for lever, name in engine.meters.items()}
        self.ramp_lever, self.ramp_piece, self.exit_piece = [], [], {}
        by_cell = {}
        for l in engine.sc["link"]:
            if l.get("facility_type") == "on_ramp":
                by_cell[first_cell[l["to_node_id"]]] = l["link_id"]
            elif l.get("facility_type") == "off_ramp":
                self.exit_piece[last_cell[l["from_node_id"]]] = engine.pieces[l["link_id"]][0].name
        for r in c.on_ramps:
            link_id = by_cell[r.cell]
            self.ramp_piece.append(engine.pieces[link_id][0].name)
            self.ramp_lever.append(ramp_lever.get(link_id))
        self.ramp_origin = [engine.links[engine.piece_of[p].link_id]["from_node_id"] for p in self.ramp_piece]

    def controller(self, corridor_controller) -> Controller:
        """Wrap a corridor controller (``rates(State, Corridor)``) for Engine.run."""
        c = self.cs.corridor

        def act(obs: Observation) -> dict[str, float]:
            density = np.array([obs.lane_density[p] for p in self.cell_piece])
            levers = self.ramp_lever
            state = State(obs.t_s, density, np.array([obs.ramp_waiting.get(lv, 0.0) for lv in levers]),
                          np.array([obs.ramp_demand.get(lv, 0.0) for lv in levers]))
            rates = corridor_controller.rates(state, c)
            return {lv: float(r) for lv, r in zip(levers, rates) if lv is not None}
        return act

    def result(self, run: Run) -> Result:
        """The run as a corridor :class:`Result`, trimmed to when the corridor empties."""
        e, c = self.e, self.cs.corridor
        T, dt = e.tsize, e.dt
        cells = [e.index[p] for p in self.cell_piece]
        ramps = [e.index[p] for p in self.ramp_piece]
        flow_in = np.diff(run.arr, axis=1) / dt * 3600
        flow_out = np.diff(run.dep, axis=1) / dt * 3600
        density = (run.occupancy[cells] / c.cell_km).T
        outflow = flow_out[cells].T
        exit_flow = np.zeros_like(outflow)
        for cell, name in self.exit_piece.items():
            exit_flow[:, cell] = flow_in[e.index[name]]
        origin_row = {o: i for i, (o, _, _) in enumerate(e.origins)}
        ramp_q = np.array([run.origin_queue[origin_row[o]] if o in origin_row else np.zeros(T)
                           for o in self.ramp_origin]) + run.waiting[ramps]
        ramp_queue = ramp_q.T
        first_link = next(l for l, cells in self.cs.cells_of_link.items() if cells[0] == 0)
        origin = run.origin_queue[origin_row[e.links[first_link]["from_node_id"]]]
        lever_col = {lv: j for j, lv in enumerate(e.meters)}
        cols = [run.meter_rate[:, lever_col[lv]] if lv in lever_col else np.full(T, r.capacity)
                for lv, r in zip(self.ramp_lever, c.on_ramps)]
        meters = np.stack(cols, axis=1) if cols else np.zeros((T, 0))
        lanes = np.tile(np.array(c.lanes, float), (T, 1))
        for k in range(T):
            for name, n_open in e.lanes_at(k * dt).items():
                if name in self.cell_piece:
                    lanes[k, self.cell_piece.index(name)] = n_open
        total_rate = sum(r for _, _, r in e.origins)
        in_system = density.sum(1) * c.cell_km + ramp_queue.sum(1) + origin
        demand_left = np.cumsum(total_rate[::-1])[::-1] > 0
        busy = np.nonzero((in_system > 0.01) | demand_left)[0]
        end = int(busy[-1]) + 1 if len(busy) else 1
        exits = sum(run.dep[e.index[n], end] for n in self.exit_piece.values())
        r = Result(corridor=c, dt_s=dt, t_s=np.arange(end) * dt, density=density[:end], outflow=outflow[:end],
                   exit_flow=exit_flow[:end], ramp_queue=ramp_queue[:end], ramp_flow=flow_out[ramps].T[:end],
                   meter_rate=meters[:end], origin_queue=origin[:end], lanes_open=lanes[:end],
                   speed_limit=np.full((end, c.n_cells), c.free_speed),
                   entered=float(dt * total_rate.sum()), left=float(run.dep[cells[-1], end] + exits),
                   final_vehicles=run.metrics["vehicles_left_at_horizon"])
        r.metrics = summarise(r)
        return r


def _sink_from(origin: str, out_links: dict, links: dict) -> str:
    """Breadth-first search for a node with no outgoing links."""
    seen, todo = {origin}, deque([origin])
    while todo:
        node = todo.popleft()
        if not out_links[node]:
            return node
        for l in out_links[node]:
            nxt = links[l]["to_node_id"]
            if nxt not in seen:
                seen.add(nxt)
                todo.append(nxt)
    raise ScenarioError(f"no destination reachable from {origin!r}")
