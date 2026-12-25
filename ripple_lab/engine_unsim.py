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
* ``dynamic_user_optimum`` behaviour runs UNsim's reactive route choice
  (``duo``, ``duo_multipoint`` or ``duo_logit``) with the scenario's update
  interval; the route trees are kept across steps so stepped runs equal one
  uninterrupted run (docs/route-choice-r1.md). With ``drop="ltm"`` it runs
  in :meth:`JaxModel._duo_step`: UNsim's DUO step with the LTM capacity
  drop, per-step capacities and ramp storage (docs/route-choice-r2.md).
  :meth:`Engine.simulate_jax` runs UNsim's own JAX DUO, as a reference.
* ``lane_closure`` events and ``ramp_meter`` levers become per-step link
  capacities. ``speed_limit`` levers too: a limit v caps each piece in the
  lever's area at lanes open x c(v), c(v) = v w k_jam / (v + w) from the
  piece's triangular diagram; the LTM keeps its free speed, so the slower
  crossing below c(v) is reported as ``limit_delay_veh_h``, not simulated
  (docs/speed-limits-unsim.md).

Two ways to run:

* :meth:`Engine.run` steps UNsim's pure-Python model one time step at a time
  (or, with the LTM capacity drop, our JAX step in chunks of one control
  period), so controllers (e.g. ALINEA) can act in the loop.
* :meth:`Engine.jax` returns a :class:`JaxModel`: total time spent as a
  differentiable function of the meter plan, using UNsim's JAX step function
  with per-step capacities. This uses private UNsim names (``ScanCarry``,
  ``_make_fake_state``, ``_reconstruct_state``); UNsim is pinned to 0.16.0.

Capacity drop (``drop="ltm"`` in :meth:`Engine.run`, ``drop=True`` in
:meth:`Engine.jax`): the node rules of van der Gun, Pel and van Arem (2017) on
UNsim's triangular link model, in :meth:`JaxModel.step` (evidence in
docs/ltm-capacity-drop-s2.md). ``drop="ctm"`` bolts on the corridor engine's
rule instead, for comparison only; it creates a ghost queue.

* ``signal`` levers (spec v0.2) become per-step outflow capacities of
  the stage's incoming links: capacity on green, zero on red and in the
  intergreen (:mod:`ripple_lab.signals`). Junctions with several incoming
  and outgoing links take per-incoming-link turning fractions from the fixed
  splits (UNsim's general node, the incremental node model). Signal
  approaches are exempt from the capacity drop: a red light is not a
  breakdown, and saturation flow is already a discharge-from-standstill rate
  (docs/signals-literature-and-plan.md).

Not yet modelled: moving jams (van der Gun's inverted-lambda link model);
gradients through route choice with the drop are unchecked.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, NamedTuple

import numpy as np

from .corridor import Result, State, summarise
from .scenario import CorridorScenario, ScenarioError
from .signals import SignalSpec, SignalState

INF = 1e10
TOL = 1e-7  # veh/s: a link "could not send" when its outflow falls this far below its demand
RAMPS = ("on_ramp", "off_ramp")
# drop="moving": coasting density as a share of the way from critical to jam density;
# 20/130 gives 40 veh/km/lane on E1's class (docs/scenario-generators-plan.md, decision 1)
COASTING_SHARE = 20.0 / 130.0
# long-term freeway work-zone capacity, pc/h per open lane, by (normal lanes,
# open lanes): FHWA Traffic Analysis Toolbox Vol. XII, ch. 4, Table 28 (HCM 2010)
FHWA_WORK_ZONE = {(2, 1): 1400.0, (3, 2): 1450.0, (3, 1): 1450.0, (4, 3): 1500.0, (4, 2): 1450.0, (4, 1): 1350.0}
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
    # (carry, dropped, step) of the JAX run, for model-based controllers
    # (drop="ltm" only): a perfect state estimate
    state: tuple | None = None
    # per scenario road link (UNsim engine): vehicles that have reached the
    # stop line and not left, N_U(t - L/v_f) - N_D(t), summed over the
    # link's pieces; the flow reaching the stop line in the last step (veh/h);
    # and vehicles on the link
    link_queue: dict[str, float] = field(default_factory=dict)
    link_arrival: dict[str, float] = field(default_factory=dict)
    link_vehicles: dict[str, float] = field(default_factory=dict)
    # signal lever_id -> (stage, in intergreen, seconds of the current green)
    signals: dict[str, tuple[int, bool, float]] = field(default_factory=dict)
    # origin node -> vehicles waiting to enter the network (vertical queue)
    origin_queue: dict[str, float] = field(default_factory=dict)


Controller = Callable[[Observation], dict[str, float]]  # lever_id -> meter rate (veh/h), speed limit (km/h) or signal stage


class Engine:
    """A scenario compiled for UNsim. Build once; every run gets a fresh world."""

    def __init__(self, sc: dict, dt_s: float = 10.0, horizon_s: float | None = None):
        self.sc, self.dt = sc, float(dt_s)
        b = sc["behaviour"]
        self.logit_temperature = 60.0
        if b["model"] == "fixed_splits":
            self.route_choice, self.route_update_steps = "fix", None
        elif b["model"] == "dynamic_user_optimum":
            if b.get("splits"):
                raise ScenarioError("dynamic_user_optimum routes by destination; remove the fixed splits")
            if "logit_temperature_s" in b:
                self.route_choice = "duo_logit"
                self.logit_temperature = float(b["logit_temperature_s"])
            else:
                self.route_choice = {"average_density": "duo", "multipoint": "duo_multipoint"}[
                    b.get("travel_time", "average_density")]
            k = float(b.get("update_interval_s", 300)) / self.dt
            if abs(k - round(k)) > 1e-9 or round(k) < 1:
                raise ScenarioError(f"update_interval_s must be a whole number of {self.dt:g} s steps")
            self.route_update_steps = int(round(k))
        else:
            raise ScenarioError(f"the UNsim engine reads fixed_splits or dynamic_user_optimum, not "
                                f"{b['model']!r} (UNsim has no dynamic user equilibrium)")
        phys = sc.get("physics", {})
        cell = phys.get("cell_length")
        p = phys.get("merge_priority")
        self.capacity_drop = float(phys.get("capacity_drop", 0.0))
        # drop="moving": density of the coasting state, as a share of the way from each
        # link's critical density to its jam density
        self.coasting_share = float(phys.get("coasting_density", COASTING_SHARE))
        self.closure_capacity = phys.get("closure_capacity")
        if self.closure_capacity not in (None, "fhwa_long_term"):
            raise ScenarioError(f"closure_capacity must be 'fhwa_long_term' or absent, not {self.closure_capacity!r}")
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

        # turning fractions from fixed splits, per incoming link: diverge
        # ratios at one-in nodes, a turning-fraction matrix at general nodes
        shares: dict[str, dict[str, float]] = {}
        for s in sc["behaviour"].get("splits", []):
            node = links[s["from_link_id"]]["to_node_id"]
            if s["to_link_id"] not in out_links[node]:
                raise ScenarioError(f"split {s['from_link_id']}->{s['to_link_id']}: links do not meet")
            shares.setdefault(s["from_link_id"], {})[s["to_link_id"]] = float(s["share"])
        self.diverge: dict[str, dict[str, float]] = {}
        self.turning: dict[str, dict[str, dict[str, float]]] = {}  # node -> in piece -> out piece -> share
        self.turn: dict[tuple[str, str], float] = {}  # (in link, out link) -> share, scenario links
        for node, outs in out_links.items():
            if self.route_choice != "fix" or not outs:
                continue
            for inl in in_links[node]:
                if len(outs) == 1:
                    self.turn[(inl, outs[0])] = 1.0
                    continue
                given = shares.get(inl, {})
                rest = [o for o in outs if o not in given]
                if len(rest) != 1:
                    raise ScenarioError(f"node {node!r}: give split shares from {inl!r} for all but one outgoing link")
                ratio = {**given, rest[0]: 1.0 - sum(given.values())}
                if min(ratio.values()) < -1e-12:
                    raise ScenarioError(f"node {node!r}: split shares from {inl!r} exceed 1")
                self.turn.update({(inl, o): max(r, 0.0) for o, r in ratio.items()})
            if len(outs) < 2:
                continue
            if not in_links[node]:
                raise ScenarioError(f"node {node!r}: give split shares for all but one outgoing link")
            if len(in_links[node]) == 1:
                inl = in_links[node][0]
                self.diverge[node] = {self.pieces[o][0].name: self.turn[(inl, o)] for o in outs}
            else:
                self.turning[node] = {self.pieces[i][-1].name: {self.pieces[o][0].name: self.turn[(i, o)] for o in outs}
                                      for i in in_links[node]}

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
        # origin nodes, once each (several demand rows may share one)
        self.origin_nodes = list(dict.fromkeys(o for o, _, _ in self.origins))

        # events: lane closures as (piece name, start, end, lanes open)
        self.closures = []
        for e in sc.get("events", []):
            if e["type"] != "lane_closure":
                raise ScenarioError(f"UNsim engine does not support event type {e['type']!r}")
            for pc in self.pieces_on(e):
                self.closures.append((pc.name, 60.0 * e["start_min"], 60.0 * e["end_min"], int(e["lanes_open"])))

        # levers
        self.meters: dict[str, str] = {}  # lever_id -> on-ramp piece name
        self.speed_levers: dict[str, list[str]] = {}  # lever_id -> road piece names in its area
        self.signals: dict[str, SignalSpec] = {}  # lever_id -> stages of incoming links
        self.unsupported_levers = []
        for lever in sc.get("levers", []):
            if lever["type"] == "ramp_meter":
                l = links.get(lever["link_id"])
                if l is None or l.get("facility_type") != "on_ramp":
                    raise ScenarioError(f"ramp_meter lever must name an on-ramp link, not {lever['link_id']!r}")
                self.meters[lever["lever_id"]] = self.pieces[lever["link_id"]][0].name
            elif lever["type"] == "speed_limit":
                area = [pc for seg in lever["area"] for pc in self.pieces_on(seg)]
                if any(pc.facility in RAMPS for pc in area):
                    raise ScenarioError(f"speed_limit {lever['lever_id']!r}: the area must be road, not ramps")
                self.speed_levers[lever["lever_id"]] = [pc.name for pc in area]
            elif lever["type"] == "signal":
                try:
                    spec = SignalSpec.from_lever(lever, self.dt)
                except ValueError as err:
                    raise ScenarioError(str(err)) from None
                for links_k in spec.stages:
                    for l in links_k:
                        if links[l].get("facility_type", "road") in RAMPS:
                            raise ScenarioError(f"signal {spec.lever_id!r}: {l!r} is a ramp")
                self.signals[spec.lever_id] = spec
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
        # vehicles each metered ramp can store (rpl_storage; unlimited if absent)
        self.meter_storage = {lever: float(self.links[self.piece_of[name].link_id].get("rpl_storage", math.inf))
                              for lever, name in self.meters.items()}
        # road links: storage (vehicles at jam density) and each piece's
        # free-flow traversal in steps, for stop-line queues
        self.road_links = [l["link_id"] for l in sc["link"] if l.get("facility_type", "road") not in RAMPS]
        self.link_storage = {l: sum(pc.lanes * pc.length_km for pc in self.pieces[l])
                             * float(self.links[l].get("rpl_jam_density", 150.0)) for l in self.road_links}
        self.tau = {pc.name: pc.length_km / pc.free_speed * 3600 / self.dt for pc in self.all_pieces}
        # per signal and stage, the UNsim rows (last piece of each link) it opens
        self.signal_rows = {lv: [[self.index[self.pieces[l][-1].name] for l in st] for st in spec.stages]
                            for lv, spec in self.signals.items()}
        self.signal_approach = np.zeros(len(self.index), bool)
        for rows in self.signal_rows.values():
            for st in rows:
                self.signal_approach[st] = True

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
                  print_mode=0, save_mode=0, route_choice=self.route_choice,
                  logit_temperature=self.logit_temperature)
        xy = {n["node_id"]: (n.get("x_coord", 0.0), n.get("y_coord", 0.0)) for n in self.sc["node"]}
        for node, (x, y) in xy.items():
            W.addNode(node, x=x, y=y, diverge_ratio=self.diverge.get(node), turning_fractions=self.turning.get(node))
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
            # one demand window per run of equal rates (DUO scans its windows every step)
            ks = np.nonzero(rate)[0]
            if len(ks):
                breaks = np.nonzero((np.diff(ks) != 1) | (np.diff(rate[ks]) != 0))[0] + 1
                for run in np.split(ks, breaks):
                    W.adddemand(o, dest, t_start=run[0] * self.dt, t_end=(run[-1] + 1) * self.dt,
                                flow=float(rate[run[0]]))
        W.finalize_scenario()
        if self.route_choice == "fix":
            total = {o: np.zeros(self.tsize) for o in self.origin_nodes}
            for o, _, rate in self.origins:
                total[o] = total[o] + rate
            for o, rate in total.items():  # same values as the table, without its linear scan
                W.get_node(o).get_demand_at = (
                    lambda t, r=rate, dt=self.dt: float(r[int(round(t / dt))]) if t < len(r) * dt else 0.0)
        else:
            _keep_route_trees(W, self.route_update_steps)
        return W

    def check_route_depth(self) -> None:
        """UNsim's own route search stops after sqrt(nodes) + 10 links. Refuse
        the Python mode where even a free-flow trip needs more; the JAX step
        searches to the end (:meth:`JaxModel._trees`)."""
        from .generators import free_flow_paths

        limit, worst = int(len(self.sc["node"]) ** 0.5) + 10, 0
        paths = free_flow_paths(self.sc)
        for o, d, _ in self.origins:
            via, node, hops = paths[o][1], d, 0
            while node in via and via[node] is not None:
                node, hops = self.links[via[node]]["from_node_id"], hops + 1
            worst = max(worst, hops)
        if worst > limit:
            raise ScenarioError(f"a trip crosses {worst} links but UNsim's route search stops at {limit}; "
                                "use drop='ltm' or 'moving' (the JAX step)")

    def advance(self, W, n_steps: int = 1) -> None:
        """Simulate ``n_steps`` steps of a world from :meth:`world`."""
        if self.route_choice == "fix":
            W.exec_simulation(duration_t=n_steps * self.dt)
        else:
            W._exec_duo(n_steps * self.dt, route_update_interval=self.route_update_steps)

    def wave_speed(self, pc: Piece) -> float:
        """Backward wave speed (km/h) of a piece's triangular diagram, as built in :meth:`world`."""
        jam = float(self.links[pc.link_id].get("rpl_jam_density", 150.0))
        return pc.lane_capacity / (jam - pc.lane_capacity / pc.free_speed)

    def lane_capacity_at(self, pc: Piece, limit_kmh: float) -> float:
        """Per-lane capacity (veh/h) under a speed limit: the free branch takes
        the limit's slope, the congested branch is unchanged, so
        c(v) = v w k_jam / (v + w). At or above the free speed: the capacity."""
        if limit_kmh >= pc.free_speed:
            return pc.lane_capacity
        v = max(float(limit_kmh), 0.0)
        w = self.wave_speed(pc)
        jam = float(self.links[pc.link_id].get("rpl_jam_density", 150.0))
        return min(pc.lane_capacity, v * w * jam / (v + w))

    def limits_by_piece(self, limits: dict[str, float]) -> dict[str, float]:
        """Speed limit (km/h) per limited piece; the lowest where levers overlap.
        Pieces at or above their free speed are left out."""
        out: dict[str, float] = {}
        for lever, v in limits.items():
            for name in self.speed_levers.get(lever, []):
                if v < self.piece_of[name].free_speed:
                    out[name] = min(out.get(name, math.inf), float(v))
        return out

    def no_limits(self) -> dict[str, float]:
        """Every speed lever at its area's free speed (no limit)."""
        return {lv: max(self.piece_of[n].free_speed for n in names) if names else math.inf
                for lv, names in self.speed_levers.items()}

    def limit_factors(self, limits: dict[str, float]) -> np.ndarray:
        """Per UNsim link: c(v) / capacity under the given limits (1 = none)."""
        f = np.ones(len(self.index))
        for name, v in self.limits_by_piece(limits).items():
            pc = self.piece_of[name]
            f[self.index[name]] = self.lane_capacity_at(pc, v) / pc.lane_capacity
        return f

    def closed_lane_capacity(self, pc: Piece, lanes_open: int, drop: bool) -> float:
        """Capacity (veh/h) per open lane of a piece under a lane closure.

        Without ``physics.closure_capacity``: the piece's own lane capacity.
        With ``"fhwa_long_term"``: the long-term freeway work-zone capacity by
        normal -> open lanes (FHWA Traffic Analysis Toolbox Vol. XII, Table
        28, from HCM 2010), read as a queue discharge rate: with the capacity
        drop on, the capacity is that rate / (1 - drop), so the dropped
        discharge equals the table. Never above the piece's own lane capacity.
        Cars only, so pc/h = veh/h (docs/ripple-map-v1-1.md)."""
        if self.closure_capacity is None or lanes_open >= pc.lanes or lanes_open <= 0:
            return pc.lane_capacity
        key = (pc.lanes, lanes_open)
        if key not in FHWA_WORK_ZONE:
            raise ScenarioError(f"no work-zone capacity for {pc.lanes} -> {lanes_open} lanes ({pc.name})")
        q = FHWA_WORK_ZONE[key] / ((1 - self.capacity_drop) if drop else 1.0)
        return min(pc.lane_capacity, q)

    def link_states(self, arr_at, dep_now) -> tuple[dict, dict, dict]:
        """Stop-line queue, stop-line arrival flow (veh/h) and vehicles per
        road link. ``arr_at(row, back)``: cumulative arrivals ``back`` steps
        before now (fractional, 0 before the start); ``dep_now(row)``:
        cumulative departures now."""
        queue, arrival, vehicles = {}, {}, {}
        for l in self.road_links:
            q = a = v = 0.0
            for pc in self.pieces[l]:
                i, tau = self.index[pc.name], self.tau[pc.name]
                reached = arr_at(i, tau)
                q += max(reached - dep_now(i), 0.0)
                v += arr_at(i, 0.0) - dep_now(i)
            a = (reached - arr_at(i, tau + 1)) / self.dt * 3600  # at the last piece's end
            queue[l], arrival[l], vehicles[l] = q, a, v
        return queue, arrival, vehicles

    def signal_states(self, states: dict[str, SignalState]) -> dict[str, tuple[int, bool, float]]:
        return {lv: (st.stage, st.inter, st.green_elapsed() * self.dt) for lv, st in states.items()}

    def signal_step(self, states: dict[str, SignalState], requests: dict) -> tuple[np.ndarray, list[int]]:
        """Advance every signal one step; returns a per-row green mask (False
        on a red signal approach) and each signal's green stage (-1 in the
        intergreen)."""
        mask = np.ones(len(self.index), bool)
        shown = []
        for lv, spec in self.signals.items():
            g = states[lv].step(spec, requests.get(lv))
            shown.append(-1 if g is None else g)
            for k, rows in enumerate(self.signal_rows[lv]):
                if k != g:
                    mask[rows] = False
        return mask, shown

    def lanes_at(self, t: float) -> dict[str, int]:
        """Open lanes on closed pieces at time t."""
        out: dict[str, int] = {}
        for name, start, end, lanes in self.closures:
            if start <= t < end:
                out[name] = min(out.get(name, self.piece_of[name].lanes), lanes)
        return out

    # ------------------------------------------------------------------ Python mode
    def run(self, controller: Controller | None = None, control_period_s: float = 60.0,
            drop: str | None = None, storage: bool = False) -> "Run":
        """Simulate. ``controller`` returns meter rates (veh/h), speed limits
        (km/h) or signal stages by lever_id; levers it does not mention keep
        their last value. Signals advance every step under the latest
        requested stage (:class:`~ripple_lab.signals.SignalState`); with
        signals, set ``control_period_s`` to the controller's decision step.

        ``drop`` selects the capacity drop, of size ``physics.capacity_drop``:

        * ``None``: none. Runs UNsim's pure-Python model step by step.
        * ``"ltm"``: the LTM capacity drop of :meth:`JaxModel.step` (after van
          der Gun et al., 2017). Runs the JAX step in jitted chunks of one
          control period, calling the controller between chunks.
        * ``"moving"``: ``"ltm"``'s node rules on the inverted-lambda link model
          of van der Gun et al. (2017, section 5), so queue heads can leave
          bottlenecks and jams move upstream (docs/moving-jams-plan.md). Road
          pieces that can drop take it; ramp stubs and signal approaches keep
          ``"ltm"``'s triangular links.
        * ``"ctm"``: the corridor engine's rule bolted on (a piece's inflow
          capacity times (1 - drop) while a road piece feeding it is over
          critical density). For comparison only: on LTM links it leaves a
          ghost queue downstream of a bottleneck (docs/engine-spike-s1.md,
          finding 5).

        ``storage=True`` (with ``drop="ltm"`` only) keeps each metered ramp's
        queue within its ``rpl_storage``: the meter releases at least what
        that needs, whatever the controller asks (see :meth:`JaxModel.step`).
        """
        if self.route_choice != "fix" and drop == "ctm":
            raise ScenarioError("the bolted-on CTM drop is not combined with route choice; use drop='ltm'")
        if drop in ("ltm", "moving"):
            return self._run_jax(controller, control_period_s, storage, moving=drop == "moving")
        if drop not in (None, "ctm"):
            raise ValueError(f"drop must be None, 'ltm', 'moving' or 'ctm', not {drop!r}")
        if storage:
            raise ValueError("storage limits need drop='ltm' or 'moving' (the JAX step)")
        if self.route_choice != "fix":
            self.check_route_depth()
        ctm_drop = self.capacity_drop if drop == "ctm" else 0.0
        W = self.world()
        L = W.LINKS
        idx = self.index
        meter = {lever: self.piece_of[name].lanes * self.piece_of[name].lane_capacity
                 for lever, name in self.meters.items()}
        meter_rec, next_control = [], 0.0
        limits, limit_rec = self.no_limits(), []
        sig, requests, sig_rec = {lv: SignalState.start(sp) for lv, sp in self.signals.items()}, {}, []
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
            control_now = controller is not None and t >= next_control
            if control_now:
                acts = controller(self.observe(W, T, sig))
                meter.update({k: v for k, v in acts.items() if k in self.meters})
                limits.update({k: float(v) for k, v in acts.items() if k in self.speed_levers})
                requests.update({k: int(v) for k, v in acts.items() if k in self.signals})
            limited = self.limits_by_piece(limits)
            for pc in self.all_pieces:
                if pc.facility in RAMPS:
                    continue
                lane_q = self.lane_capacity_at(pc, limited[pc.name]) if pc.name in limited else pc.lane_capacity
                if pc.name in closed:
                    lane_q = min(lane_q, self.closed_lane_capacity(pc, closed[pc.name], bool(ctm_drop)))
                q = (closed.get(pc.name, pc.lanes)) * lane_q / 3600
                lk = L[idx[pc.name]]
                cap = q if (pc.name in closed or pc.name in limited) else INF
                lk.capacity_out = cap
                if ctm_drop and any(self._over_critical(L[u], T, closed) for u in feeders[lk.id]):
                    cap = (1 - ctm_drop) * q
                lk.capacity_in = cap
            if control_now:
                for lever, rate in meter.items():
                    cap = self.piece_of[self.meters[lever]].lanes * self.piece_of[self.meters[lever]].lane_capacity
                    L[idx[self.meters[lever]]].capacity_out = float(np.clip(rate, 0.0, cap)) / 3600
                next_control = t + control_period_s
            if self.signals:
                green, shown = self.signal_step(sig, requests)
                for i in np.nonzero(~green)[0]:
                    L[i].capacity_out = 0.0
                sig_rec.append(shown)
            meter_rec.append([meter[k] for k in self.meters])
            limit_rec.append([limits[k] for k in self.speed_levers])
            self.advance(W)
        seconds = time.perf_counter() - t0
        arr = np.array([lk.cum_arrival for lk in L])
        dep = np.array([lk.cum_departure for lk in L])
        hist = np.array([W.NODES[self.node_index[o]].demand_queue_history for o in self.origin_nodes])
        queues = np.concatenate([np.zeros((len(self.origin_nodes), 1)), hist[:, :-1]], axis=1)
        return Run(self, arr, dep, queues, np.array(meter_rec).reshape(self.tsize, len(self.meters)),
                   final_queue=float(hist[:, -1].sum()), seconds=seconds,
                   speed_limit=np.array(limit_rec).reshape(self.tsize, len(self.speed_levers)),
                   signal_stage=np.array(sig_rec, int).reshape(self.tsize, len(self.signals)))

    def _run_jax(self, controller: Controller | None, control_period_s: float, storage: bool = False,
                 moving: bool = False) -> "Run":
        jm = self.jax("rate", control_period_s, drop=True, storage=storage, moving=moving)
        jnp = jm.jnp
        n_per = jm.steps_per_period if controller is not None else self.tsize
        sig, requests, sig_rec = {lv: SignalState.start(sp) for lv, sp in self.signals.items()}, {}, []
        next_control = 0.0
        if self.signals:
            n_per = 1  # signals change capacities step by step
        green = jnp.ones(jm.config.n_links)
        meter = np.array([self.piece_of[n].lanes * self.piece_of[n].lane_capacity for n in self.meters.values()])
        limits, limit_rec = self.no_limits(), []
        carry, dropped = jm.init_carry(), jm.init_drop()
        flows_in, flows_out, queues, flags, meter_rec = [], [], [], [], []
        t0 = time.perf_counter()
        k0 = 0
        while k0 < self.tsize:
            n = min(n_per, self.tsize - k0)
            call = controller is not None and (not self.signals or k0 * self.dt >= next_control - 1e-9)
            if call and self.signals:
                next_control = k0 * self.dt + control_period_s
            if call:
                rates = controller(self._observe_carry(carry, k0, jm, dropped, sig))
                requests.update({k: int(v) for k, v in rates.items() if k in self.signals})
                for j, lever in enumerate(self.meters):
                    if lever in rates:
                        meter[j] = float(np.clip(rates[lever], 0.0, self.piece_of[self.meters[lever]].lanes
                                                 * self.piece_of[self.meters[lever]].lane_capacity))
                limits.update({k: float(v) for k, v in rates.items() if k in self.speed_levers})
            if self.signals:
                mask, shown = self.signal_step(sig, requests)
                green = jnp.array(mask, dtype=jnp.float64)
                sig_rec.append(shown)
            carry, dropped, outs, fl = jm.chunk(n)(carry, dropped, k0, jnp.array(meter, dtype=jnp.float64),
                                                   jnp.array(self.limit_factors(limits)), green)
            flows_in.append(np.array(outs.inflow_rates))
            flows_out.append(np.array(outs.outflow_rates))
            queues.append(np.array(outs.demand_queue))
            flags.append(np.array(fl))
            meter_rec.extend([meter.copy()] * n)
            limit_rec.extend([[limits[k] for k in self.speed_levers]] * n)
            k0 += n
        seconds = time.perf_counter() - t0
        zero = np.zeros((1, jm.config.n_links))
        arr = np.cumsum(np.concatenate([zero] + flows_in) * self.dt, axis=0).T
        dep = np.cumsum(np.concatenate([zero] + flows_out) * self.dt, axis=0).T
        hist = np.concatenate(queues)[:, np.array(jm.origin_nodes)].T
        q = np.concatenate([np.zeros((hist.shape[0], 1)), hist[:, :-1]], axis=1)
        run = Run(self, arr, dep, q, np.array(meter_rec).reshape(self.tsize, len(self.meters)),
                  final_queue=float(hist[:, -1].sum()), seconds=seconds,
                  speed_limit=np.array(limit_rec).reshape(self.tsize, len(self.speed_levers)),
                  signal_stage=np.array(sig_rec, int).reshape(self.tsize, len(self.signals)))
        run.dropped = np.concatenate(flags).T  # (links, steps)
        return run

    def _observe_carry(self, carry, T: int, jm: "JaxModel", dropped=None, sig=None) -> Observation:
        arr = np.array(carry.cum_arrival_w)
        dep_now = np.array(carry.cum_departure_w[:, -1])
        dq = np.array(carry.demand_queue)
        occ = arr[:, -1] - dep_now
        just_in = arr[:, -1] - arr[:, -2] if T > 0 else arr[:, -1]
        density = {pc.name: occ[self.index[pc.name]] / pc.length_km / pc.lanes
                   for pc in self.all_pieces if pc.facility not in RAMPS}
        waiting, demand = {}, {}
        rate_of = {o: r for o, _, r in self.origins}
        for lever, name in self.meters.items():
            i = self.index[name]
            origin = self.ramp_origin_of[lever]
            waiting[lever] = float(dq[self.node_index[origin]] + max(occ[i] - just_in[i], 0.0))
            r = rate_of.get(origin)
            demand[lever] = float(r[T] * 3600) if r is not None and T < len(r) else 0.0  # none after the horizon
        Wn = arr.shape[1] - 1  # column Wn is now, column Wn - b is b steps ago

        def arr_at(i, back):
            if back > T:
                return 0.0
            x = Wn - back
            lo = int(math.floor(x))
            return float(arr[i, lo] + (x - lo) * (arr[i, min(lo + 1, Wn)] - arr[i, lo]))

        queue, arrival, vehicles = self.link_states(arr_at, lambda i: float(dep_now[i]))
        return Observation(T * self.dt, density, waiting, demand, state=(carry, dropped, T), link_queue=queue,
                           link_arrival=arrival, link_vehicles=vehicles, signals=self.signal_states(sig or {}),
                           origin_queue={o: float(dq[self.node_index[o]]) for o in self.origin_nodes})

    def _over_critical(self, lk, T: int, closed: dict) -> bool:
        pc = self.piece_of[lk.name]
        k = (lk.cum_arrival[T] - lk.cum_departure[T]) / (pc.length_km * 1000)
        n = closed.get(pc.name, pc.lanes)
        q = n * self.closed_lane_capacity(pc, n, True) / 3600
        return k > q / (pc.free_speed / 3.6)

    def observe(self, W, T: int, sig=None) -> Observation:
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

        def arr_at(i, back):
            x = T - back
            if x < 0:
                return 0.0
            lo = int(math.floor(x))
            hi = min(lo + 1, T)
            ca = L[i].cum_arrival
            return float(ca[lo] + (x - lo) * (ca[hi] - ca[lo]))

        queue, arrival, vehicles = self.link_states(arr_at, lambda i: float(L[i].cum_departure[T]))
        oq = {o: (float(W.NODES[self.node_index[o]].demand_queue_history[T - 1]) if T > 0 else 0.0)
              for o in self.origin_nodes}
        return Observation(T * self.dt, density, waiting, demand, link_queue=queue, link_arrival=arrival,
                           link_vehicles=vehicles, signals=self.signal_states(sig or {}), origin_queue=oq)

    # ------------------------------------------------------------------ JAX mode
    def jax(self, control: str = "fraction", control_period_s: float = 60.0, drop: bool = False,
            storage: bool = False, moving: bool = False) -> "JaxModel":
        """The JAX model, built once per (control, period, drop, storage,
        moving) so repeat runs reuse its compiled functions."""
        key = (control, float(control_period_s), bool(drop), bool(storage), bool(moving))
        cache = self.__dict__.setdefault("_jax_models", {})
        if key not in cache:
            cache[key] = JaxModel(self, control, control_period_s, drop, storage, moving)
        return cache[key]

    def with_demand(self, factors) -> "Engine":
        """The same network with each origin's demand multiplied, step by
        step, by ``factors`` (origins x steps, in the order of ``origins``)."""
        import copy

        factors = np.asarray(factors, float)
        if factors.shape != (len(self.origins), self.tsize):
            raise ValueError(f"factors must be {(len(self.origins), self.tsize)}, not {factors.shape}")
        e = copy.copy(self)
        e.origins = [(o, d, r * f) for (o, d, r), f in zip(self.origins, factors)]
        e.__dict__.pop("_jax_models", None)
        return e

    def simulate_jax(self) -> "Run":
        """One forward run of UNsim's JAX DUO model (``simulate_duo``), for
        route-choice scenarios with no lane closures (per-step capacities are
        not yet wired into the DUO step). Meters, if any, stay open."""
        import jax
        import jax.numpy as jnp
        from unsim import unsim_diff as ud

        if self.route_choice == "fix":
            raise ScenarioError("simulate_jax runs route choice; fixed splits use jax()")
        if self.closures:
            raise ScenarioError("lane closures are not yet supported with route choice in JAX")
        jax.config.update("jax_enable_x64", True)
        params, config = ud.world_to_jax(self.world(), dtype="float64")
        k = self.route_update_steps
        n_toll = int(math.ceil(config.tsize / k))
        config = config._replace(route_update_interval=k, toll_step_size=k, n_toll_steps=n_toll)
        params = params._replace(toll=jnp.zeros((config.n_links, n_toll), dtype=config.dtype))
        t0 = time.perf_counter()
        st = ud.simulate_duo(params, config, differentiable=False)
        arr, dep = np.array(st.cum_arrival), np.array(st.cum_departure)
        seconds = time.perf_counter() - t0
        hist = np.array(st.demand_queue_history)[[self.node_index[o] for o in self.origin_nodes]]
        queues = np.concatenate([np.zeros((hist.shape[0], 1)), hist[:, :-1]], axis=1)
        return Run(self, arr, dep, queues, np.zeros((self.tsize, len(self.meters))),
                   final_queue=float(hist[:, -1].sum()), seconds=seconds)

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
    dropped: np.ndarray | None = None  # (links, steps): link at its discharge rate (drop="ltm" only)
    speed_limit: np.ndarray | None = None  # (steps, speed levers) km/h, in the order of engine.speed_levers
    signal_stage: np.ndarray | None = None  # (steps, signals) green stage, -1 in the intergreen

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
                        "vehicles_left_at_horizon": left, "limit_delay_veh_h": self._limit_delay()}

    def _limit_delay(self) -> float:
        """Time the LTM does not simulate: vehicles entering a limited piece
        cross it at the free speed instead of the limit, so each loses
        length x (1/v - 1/v_free) that is not counted. A lower bound on the
        missing time (only the free-flow crossing)."""
        e = self.engine
        if self.speed_limit is None or not e.speed_levers:
            return 0.0
        levers = list(e.speed_levers)
        total = 0.0
        for k in range(e.tsize):
            for name, v in e.limits_by_piece(dict(zip(levers, self.speed_limit[k]))).items():
                pc = e.piece_of[name]
                i = e.index[name]
                total += (self.arr[i, k + 1] - self.arr[i, k]) * pc.length_km * (1 / v - 1 / pc.free_speed)
        return float(total)

    # ---- measurements over a window [t0_min, t1_min)
    def _window(self, t0_min: float, t1_min: float) -> tuple[int, int]:
        dt = self.engine.dt
        return int(round(60 * t0_min / dt)), int(round(60 * t1_min / dt))

    def link_inflow_veh_h(self, link_id: str, t0_min: float, t1_min: float) -> float:
        """Mean flow entering a scenario link over the window."""
        k0, k1 = self._window(t0_min, t1_min)
        i = self.engine.index[self.engine.pieces[link_id][0].name]
        return float((self.arr[i, k1] - self.arr[i, k0]) / ((k1 - k0) * self.engine.dt) * 3600)

    def link_outflow_veh_h(self, link_id: str, t0_min: float, t1_min: float) -> float:
        """Mean flow leaving a scenario link over the window."""
        k0, k1 = self._window(t0_min, t1_min)
        i = self.engine.index[self.engine.pieces[link_id][-1].name]
        return float((self.dep[i, k1] - self.dep[i, k0]) / ((k1 - k0) * self.engine.dt) * 3600)

    def link_vehicles(self, link_id: str, t0_min: float, t1_min: float) -> float:
        """Mean number of vehicles on a scenario link over the window."""
        k0, k1 = self._window(t0_min, t1_min)
        rows = [self.engine.index[pc.name] for pc in self.engine.pieces[link_id]]
        return float(self.occupancy[rows, k0:k1].sum(axis=0).mean())

    def in_system(self, t0_min: float, t1_min: float) -> float:
        """Mean number of vehicles on links or waiting at origins over the window."""
        k0, k1 = self._window(t0_min, t1_min)
        return float(self.occupancy[:, k0:k1].sum(axis=0).mean() + self.origin_queue[:, k0:k1].sum(axis=0).mean())

    def throughput_veh_h(self, t0_min: float, t1_min: float) -> float:
        """Mean flow reaching destinations over the window."""
        e = self.engine
        dests = {d for _, d, _ in e.origins}
        return sum(self.link_outflow_veh_h(l["link_id"], t0_min, t1_min)
                   for l in e.sc["link"] if l["to_node_id"] in dests)

    def mean_travel_time_s(self, t0_min: float, t1_min: float) -> float:
        """Mean trip time by Little's law (vehicles in the system over
        throughput); meaningful in a steady window."""
        return 3600 * self.in_system(t0_min, t1_min) / self.throughput_veh_h(t0_min, t1_min)


# ---------------------------------------------------------------------- JAX model
class MovingState(NamedTuple):
    """Per-link state of drop="moving" (van der Gun et al., 2017, section 5.3),
    times in steps. ``flag``: S2's drop flag on links without the model, and
    the discharge constraint being active on links with it."""

    flag: Any  # bool
    T: Any  # first undissolved time the link exit is congested (INF: none)
    t0: Any  # start of the forward path that dissolution checks next (Algorithm 6)
    sigma: Any  # start of the discharge constraint: outflow <= q_D since sigma ...
    n_sigma: Any  # ... counted from the departures at sigma
    tau: Any  # end of the discharge constraint (INF while congested)
    b_old: Any  # min over [T, window start] of N(x_L, s) - q_D s: congestion older than the window
    T_c: Any  # the coasting constraint's T: fractional, the onset within the step (plan section 9)
    n_c: Any  # N(x_L, T_c), where the exit curve has its kink


class JaxModel:
    """Total time spent as a differentiable function of the meter plan.

    ``control="rate"``: meter rates (veh/h) per control period, a cap on the
    ramp's outflow. A rate above what the ramp holds is not binding and has a
    zero gradient, so descent from "no metering" does not move.
    ``control="fraction"``: share in [0, 1] of what the ramp could send this
    step (Reilly et al., 2015, eq. 33). Always acts, so gradients flow.
    """

    def __init__(self, engine: Engine, control: str = "fraction", control_period_s: float = 60.0,
                 drop: bool = False, storage: bool = False, moving: bool = False):
        import jax
        import jax.numpy as jnp
        from unsim import unsim_diff as ud

        if control not in ("rate", "fraction"):
            raise ValueError(control)
        jax.config.update("jax_enable_x64", True)
        self.jnp, self.ud, self.e, self.control = jnp, ud, engine, control
        self.jax = jax
        self.drop = bool(drop) or bool(moving)
        self.moving = bool(moving)
        self.params, self.config = ud.world_to_jax(engine.world(), dtype="float64")
        n, T = self.config.n_links, self.config.tsize
        # route choice (R2): UNsim's DUO step with our drop rules around its node models
        self.duo = engine.route_choice != "fix"
        self.mix = None  # (share of drivers who choose anew, turning shares of the others)
        if self.duo:
            if self.config.node_fifo != "strict":
                raise ScenarioError("route choice with the drop needs UNsim's strict node FIFO")
            k_r = engine.route_update_steps
            n_toll = int(math.ceil(T / k_r))
            self.config = self.config._replace(route_update_interval=k_r, toll_step_size=k_r, n_toll_steps=n_toll)
            self.params = self.params._replace(toll=jnp.zeros((n, n_toll), dtype=self.config.dtype))
            self.origin_ids = ud._origin_ids(self.config)
            self.od_cum, self.od_cum_agg = ud._origin_cumulative_demand(self.params, self.config, self.origin_ids)
            self.params = self.params._replace(
                demand_rate=jnp.sum(self.params.od_demand_rate[:, :self.config.n_dests, :], axis=1))
        cap_out = np.full((n, T), INF)
        cap_in = np.full((n, T), INF)
        for name, start, end, lanes in engine.closures:
            pc = engine.piece_of[name]
            k0, k1 = int(math.ceil(start / engine.dt - 1e-9)), int(math.ceil(end / engine.dt - 1e-9))
            i = engine.index[name]
            q = lanes * engine.closed_lane_capacity(pc, lanes, self.drop) / 3600
            cap_out[i, k0:k1] = np.minimum(cap_out[i, k0:k1], q)
            cap_in[i, k0:k1] = np.minimum(cap_in[i, k0:k1], q)
        self.cap_out, self.cap_in = jnp.array(cap_out), jnp.array(cap_in)
        # full capacity per road link (veh/s), for speed limits: lanes open x c(v)
        full = np.full(n, INF)
        for pc in engine.all_pieces:
            if pc.facility not in RAMPS:
                full[engine.index[pc.name]] = pc.lanes * pc.lane_capacity / 3600
        self.full_cap = jnp.array(full)
        self.meter_rows = jnp.array([engine.index[n_] for n_ in engine.meters.values()], dtype=jnp.int32)
        self.meter_caps = np.array([engine.piece_of[n_].lanes * engine.piece_of[n_].lane_capacity
                                    for n_ in engine.meters.values()])
        self.steps_per_period = int(round(control_period_s / engine.dt))
        self.periods = int(math.ceil(T / self.steps_per_period))
        self.link_state = ud.compute_link_state(self.params, self.config)
        self.roads = jnp.array(engine.roads, dtype=jnp.int32)
        self.stubs = jnp.array(engine.stubs, dtype=jnp.int32)
        self.origin_nodes = jnp.array([engine.node_index[o] for o in engine.origin_nodes], dtype=jnp.int32)

        # capacity drop (van der Gun et al., 2017, section 4.5): discharge rates
        # per link and step, and how each link's demand is directed downstream
        d = engine.capacity_drop
        q_star = np.array(self.link_state.q_star)[:, None]
        self.q_accel = jnp.array((1 - d) * np.minimum(q_star, cap_out))  # leaving a queue on the link
        self.q_merge = jnp.array((1 - d) * np.minimum(q_star, cap_in))  # entering an overloaded link
        W = engine.world()
        direct = np.zeros((n, n))  # direct[j, i]: share of link i's demand bound for link j
        has_next = np.zeros(n, bool)
        for nd in W.NODES:
            ratios = engine.diverge.get(nd.name)
            turning = engine.turning.get(nd.name)
            for i in nd.inlinks.values():
                for j in nd.outlinks.values():
                    direct[j.id, i.id] = (turning[i.name][j.name] if turning else
                                          ratios[j.name] if ratios else 1.0)
                    has_next[i.id] = True
        self.direct, self.has_next = jnp.array(direct), jnp.array(has_next)
        self.adj = jnp.array(direct > 0)  # adj[j, i]: link i sends to link j
        # links whose hold at a node starts the drop: not signal approaches
        self.can_drop = jnp.array(has_next & ~engine.signal_approach)
        self.no_cap = jnp.full(n, INF)
        if self.moving:
            self._init_moving(has_next & ~engine.signal_approach)

        # ramp storage guardrail: per meter, its storage (veh), its origin node
        # and the vehicles arriving there per step (veh/s)
        self.storage = bool(storage)
        levers = list(engine.meters)
        self.meter_storage = jnp.array([min(engine.meter_storage[lv], INF) for lv in levers])
        self.meter_origins = jnp.array([engine.node_index[engine.ramp_origin_of[lv]] for lv in levers],
                                       dtype=jnp.int32)
        rate_of = {o: r for o, _, r in engine.origins}
        self.meter_arrivals = jnp.array(np.stack([rate_of.get(engine.ramp_origin_of[lv], np.zeros(T))
                                                  for lv in levers]) if levers else np.zeros((0, T)))

        self.loss = jax.jit(self._loss)
        self.loss_and_grad = jax.jit(jax.value_and_grad(self._loss))
        self.penalised_and_grad = jax.jit(jax.value_and_grad(self._penalised, has_aux=True))
        self.batch_loss = jax.jit(jax.vmap(self._loss))
        self._chunks: dict[int, Callable] = {}

    def _init_moving(self, can_drop: np.ndarray):
        """Per-link constants of the inverted-lambda diagram (van der Gun et
        al., 2017, section 4) for drop="moving", in UNsim's units (m, s, veh).

        Triangular free branch up to capacity (k_C, q_C); queue discharge
        state q_D = (1 - d) q_C at k_D = q_D / u on it; one linear congested
        branch from (k_D, q_D) to jam density, wave speed w_D; coasting state
        (k_S, q_S) on that branch. Road pieces that can drop take the model."""
        jnp, cfg, e = self.jnp, self.config, self.e
        n, dt = cfg.n_links, cfg.deltat
        u = np.array(self.params.u, float)
        kj = np.array(self.params.kappa, float)
        qc = np.array(self.link_state.q_star, float)
        L = np.array(cfg.link_lengths, float)
        road = np.zeros(n, bool)
        road[e.roads] = True
        mv = can_drop & road
        qd = (1 - e.capacity_drop) * qc
        kd = qd / u
        wd = qd / (kj - kd)
        kc = qc / u
        ks = kc + e.coasting_share * (kj - kc)
        qs = wd * (kj - ks)
        if np.any(mv & (ks <= kc)):
            raise ScenarioError("coasting density must lie above the critical density on every road piece")
        # fastest backward information (their eq. 25): from capacity to the
        # coasting state, from capacity to jam, or along the congested branch
        w = np.maximum.reduce([(qc - qs) / (ks - kc), qc / (kj - kc), wd])
        off_w = np.where(mv, L / (w * dt), INF)
        if np.any(off_w < 1 - 1e-9):
            raise ScenarioError(f"drop='moving' needs steps of at most length / {w.max() * 3.6:.1f} km/h on "
                                "every road piece (van der Gun et al., 2017, eq. 31)")
        self.mv = jnp.array(mv)
        self.qd, self.kd, self.ks, self.qs = (jnp.array(a) for a in (qd, kd, ks, qs))
        self.off_u = jnp.array(L / (u * dt))  # steps along the free branch
        self.off_wd = jnp.array(L / (wd * dt))  # steps along the congested branch
        self.off_w = jnp.array(off_w)  # steps for the fastest backward shock
        # the window must reach back along the slower congested branch
        need = int(math.ceil(float(np.max(np.where(mv, L / (wd * dt), 0.0))))) + 2
        if need > cfg.window_size:
            self.config = cfg._replace(window_size=need)
        self.dissolve_rounds = int(math.ceil(float(np.max(np.where(mv, L / (u * dt), 0.0))))) + 2

    def init_drop(self):
        """Initial drop state: per-link flags, or for drop="moving" a
        :class:`MovingState`."""
        jnp, n = self.jnp, self.config.n_links
        flag = jnp.zeros(n, bool)
        if not self.moving:
            return flag
        inf, z = jnp.full(n, INF), jnp.zeros(n)
        return MovingState(flag=flag, T=inf, t0=jnp.full(n, -INF), sigma=z, n_sigma=z, tau=z, b_old=inf, T_c=inf, n_c=z)

    def flags(self, dropped):
        """Per link: at its discharge rate (from the drop state)."""
        return dropped.flag if self.moving else dropped

    def init_carry(self):
        jnp, ud, cfg = self.jnp, self.ud, self.config
        n_dests = max(cfg.n_dests, 1)
        Wn = cfg.window_size
        z = lambda *shape: jnp.zeros(shape, dtype=cfg.dtype)  # noqa: E731
        if self.duo:  # as unsim_diff.simulate_duo (windowed carry, full per-destination history)
            n_hist = ud._n_hist(cfg)
            return ud.ScanCarry(
                cum_arrival_w=z(cfg.n_links, Wn + 1), cum_departure_w=z(cfg.n_links, Wn + 1),
                demand_queue=z(cfg.n_nodes), absorbed_count=z(cfg.n_nodes),
                cum_arrival_full=z(cfg.n_links, n_hist), cum_arrival_d=z(n_hist, cfg.n_links, cfg.n_dests),
                cum_departure_d_cur=z(cfg.n_links, cfg.n_dests),
                orig_out_d=z(self.origin_ids.shape[0], cfg.n_dests),
                prev_next_link_ids=jnp.full((cfg.n_dests, cfg.n_nodes), -1, dtype=jnp.int32),
                prev_dists=jnp.full((cfg.n_dests, cfg.n_nodes), 1e15, dtype=cfg.dtype),
                prev_link_cost=z(cfg.n_links),
            )
        return ud.ScanCarry(
            cum_arrival_w=z(cfg.n_links, Wn + 1), cum_departure_w=z(cfg.n_links, Wn + 1),
            demand_queue=z(cfg.n_nodes), absorbed_count=z(cfg.n_nodes),
            cum_arrival_full=z(cfg.n_links, 1), cum_arrival_d=z(cfg.n_links, n_dests, 1),
            cum_departure_d_cur=z(cfg.n_links, n_dests), orig_out_d=z(0, n_dests),
            prev_next_link_ids=jnp.full((n_dests, cfg.n_nodes), -1, dtype=jnp.int32),
            prev_dists=jnp.full((n_dests, cfg.n_nodes), 1e15, dtype=cfg.dtype),
            prev_link_cost=z(cfg.n_links),
        )

    def step(self, carry, dropped, k, cap_out_k, fraction_k=None, cap_in_k=None):
        """One LTM step: UNsim's demands, supplies and node model, with
        optional meter fractions and the capacity drop between them.

        Capacity drop, after van der Gun, Pel and van Arem (2017, sections 4.5
        and 6, Algorithm 7), on UNsim's triangular link model:

        * onset: a link that cannot send all its demand at its downstream node
          is limited to its accelerating discharge rate, from this step on (the
          step is recomputed, so the first step of a breakdown already flows at
          the dropped rate, as their invariance principle asks);
        * an outgoing link receiving less than the demand directed at it
          accepts at most its merging discharge rate (no memory across steps);
        * release: the limit ends once the queue at the link's exit has
          drained, i.e. its free-flow demand no longer exceeds the discharge rate.

        Their inverted-lambda link model (moving jams, stop-and-go waves) is not
        included; with a triangular link model the result is the special case
        they relate to Jin et al. (2015), where queue heads stay at bottlenecks.
        """
        ud, jnp, cfg, ls = self.ud, self.jnp, self.config, self.link_state
        dt = cfg.deltat
        if self.storage:
            # queue override (Smaragdis and Papageorgiou, 2003), every step:
            # release at least what keeps the vehicles at the ramp (its
            # origin queue plus those on the ramp stub, an upper bound on the
            # ramp queue that Run reports) within storage. Their count changes
            # only by arrivals and the release, so the bound is exact.
            i = self.meter_rows
            at_ramp = (carry.demand_queue[self.meter_origins]
                       + carry.cum_arrival_w[i, -1] - carry.cum_departure_w[i, -1])
            need = jnp.maximum((at_ramp - self.meter_storage) / dt + self.meter_arrivals[:, k], 0.0)
            cap_out_k = cap_out_k.at[i].set(jnp.maximum(cap_out_k[i], need))  # rate control
        p = self.params._replace(capacity_out=cap_out_k,
                                 capacity_in=self.cap_in[:, k] if cap_in_k is None else cap_in_k)
        if self.duo:
            return self._duo_step(carry, dropped, k, p, fraction_k, need if self.storage else None)
        fake = ud._make_fake_state(carry, cfg)
        Wn = cfg.window_size
        D = ud.compute_demands(Wn, fake, ls, p, cfg)
        R = ud.compute_supplies(Wn, fake, ls, p, cfg)
        if self.storage and fraction_k is not None:
            d = D[self.meter_rows]
            floor = jnp.where(d > TOL, need / jnp.where(d > TOL, d, 1.0), 0.0)
            fraction_k = jnp.clip(jnp.maximum(fraction_k, floor), 0.0, 1.0)
        share = 1.0 if fraction_k is None else jnp.ones_like(D).at[self.meter_rows].set(fraction_k)
        wanted = D * share  # what links want to send this step, after meters, before any drop
        if self.drop:
            qa, qm = self.q_accel[:, k], self.q_merge[:, k]
            free = ud.compute_demands(Wn, fake, ls, p._replace(capacity_out=self.no_cap), cfg)
            if self.moving:
                ms = self._dissolve(dropped, carry, k)
                flag = ms.flag & (free > qa + TOL)
                D = jnp.where(~self.mv & flag, jnp.minimum(D, qa), D)
                D, R, cap_held = self._moving_links(ms, carry, k, D, R, free, qa, p)
            else:
                dropped = dropped & (free > qa + TOL)
                D = jnp.where(dropped, jnp.minimum(D, qa), D)
        D = D * share
        inflow, outflow, dq, absorbed = ud.compute_node_transfers(k, D, R, fake, p, cfg)
        if self.drop:
            held = self.can_drop & (outflow < D - TOL)
            directed = self.direct @ D
            over = directed > R + TOL
            if self.moving:
                th_in, th_out = self._onset(ms, carry, k, directed, over, p)
                send = D
                D, R = self._drop_from_onset(D, R, held, over, directed, qa, qm, th_in, th_out)
            else:
                D = jnp.where(held, jnp.minimum(D, qa), D)
                R = jnp.where(over, jnp.minimum(R, qm), R)
            inflow, outflow, dq, absorbed = ud.compute_node_transfers(k, D, R, fake, p, cfg)
            held = held | (self.can_drop & (outflow < D - TOL))
            if self.moving:
                dropped = self._moving_update(ms, flag | held, carry, k, held, cap_held, dt * outflow, k + th_out, send)
            else:
                dropped = dropped | held
        arr_w = jnp.concatenate([carry.cum_arrival_w[:, 1:], (carry.cum_arrival_w[:, -1] + dt * inflow)[:, None]], 1)
        dep_w = jnp.concatenate([carry.cum_departure_w[:, 1:],
                                 (carry.cum_departure_w[:, -1] + dt * outflow)[:, None]], 1)
        carry = carry._replace(cum_arrival_w=arr_w, cum_departure_w=dep_w, demand_queue=dq, absorbed_count=absorbed)
        zeros = jnp.zeros((cfg.n_links, max(cfg.n_dests, 1)), dtype=cfg.dtype)
        out = ud.StepOutput(inflow_rates=inflow, outflow_rates=outflow, demand_queue=dq, inflow_d=zeros,
                            outflow_d=zeros)
        held = dt * jnp.sum(jnp.where(self.has_next, jnp.maximum(wanted - outflow, 0.0), 0.0))
        return carry, dropped, out, held

    # ---- drop="moving": the link model of van der Gun et al. (2017, section 5),
    # specialised to a triangular free branch (every free-flow state travels at
    # u) and a linear congested branch (every congested state at -w_D), so each
    # search over characteristics is a single look-back. Times in steps.
    def _at(self, w, kf, s):
        """Window ``w`` (links x window) at times ``s`` (steps, clipped to the window)."""
        Wn = self.config.window_size
        s = self.jnp.clip(s, kf - Wn, kf)
        return self.ud.interp_batch(w, Wn - (kf - s))

    def _exit(self, ms, dep, kf, s):
        """N(x_L, s) from the departure window, with the kink at the onset
        T_c: in the step holding it, the exit curve runs straight to
        N(x_L, T_c) and on from there, not straight across the step."""
        jnp = self.jnp
        T, n_T = ms.T_c, ms.n_c
        fl = jnp.floor(jnp.minimum(T, kf))
        d0, d1 = self._at(dep, kf, fl), self._at(dep, kf, fl + 1)
        a, b = jnp.maximum(T - fl, 1e-12), jnp.maximum(fl + 1 - T, 1e-12)
        bent = jnp.where(s <= T, d0 + (n_T - d0) * (s - fl) / a, n_T + (d1 - n_T) * (s - T) / b)
        inside = (T < kf) & (s > fl) & (s < fl + 1)
        return jnp.where(inside, bent, self._at(dep, kf, s))

    def _dissolve(self, ms, carry, k):
        """Algorithm 6: mark congestion at the link exit as dissolved.

        Congestion at the exit at time s is dissolved by the forward path from
        the entry at t0 if N(x0, t0) - k_D L - q_D t0 <= N(xL, s) - q_D s (their
        eq. 32) and the path reaches the exit at or after s. T advances over the
        exit times so dissolved; when it reaches now, congestion is gone, and
        the discharge constraint ends once the path arrives (tau). Each round
        tries one t0, sweeping all exit times in the window at once."""
        jnp, cfg = self.jnp, self.config
        Wn, dt, n = cfg.window_size, cfg.deltat, cfg.n_links
        L = cfg.link_lengths
        kf = jnp.asarray(k, dtype=cfg.dtype)
        arr, dep = carry.cum_arrival_w, carry.cum_departure_w
        times = kf - Wn + jnp.arange(Wn + 1, dtype=cfg.dtype)
        B = dep - self.qd[:, None] * dt * times[None, :]
        ws = kf - Wn
        rows = jnp.arange(n)
        tol = TOL * dt
        T, t0, tau, b_old, T_c, n_c = ms.T, ms.t0, ms.tau, ms.b_old, ms.T_c, ms.n_c
        for _ in range(self.dissolve_rounds):
            act = self.mv & (T <= kf)
            t0n = jnp.where(act, jnp.maximum(t0, jnp.ceil(T - self.off_u - 1e-9)), t0)
            go = act & (t0n <= kf)
            a = self._at(arr, kf, t0n) - self.kd * L - self.qd * dt * t0n
            old = T < ws  # congestion older than the window: its minimum is in b_old
            s0 = jnp.where(old, ws, T)
            ok = go & (self._at(dep, kf, s0) - self.qd * dt * s0 >= a - tol) & (~old | (b_old >= a - tol))
            # first exit time after s0 that this path cannot dissolve
            bad = (times[None, :] > s0[:, None]) & (B < (a - tol)[:, None])
            j = jnp.argmax(bad, axis=1)
            jm = jnp.maximum(j - 1, 0)
            b1, b2 = B[rows, jm], B[rows, j]
            fall = b1 - b2
            s_bad = times[jm] + jnp.where(fall > 0, (b1 - a) / jnp.where(fall > 0, fall, 1.0), 0.0)
            s_bad = jnp.where(jnp.any(bad, axis=1), jnp.maximum(s_bad, s0), INF)
            reach = t0n + self.off_u
            done = ok & (s_bad >= jnp.minimum(reach, kf)) & (reach >= kf)
            T_new = jnp.where(done, INF, jnp.where(ok, jnp.minimum(s_bad, jnp.minimum(reach, kf)), T))
            # the coasting anchor follows dissolution once it passes the onset
            past = ok & ~done & (T_new > T_c)
            n_c = jnp.where(past, self._exit(ms._replace(T_c=T_c, n_c=n_c), dep, kf, T_new), n_c)
            T_c = jnp.where(done, INF, jnp.where(past, T_new, T_c))
            T = T_new
            tau = jnp.where(done, reach, tau)
            b_old = jnp.where(ok, INF, b_old)  # T is in the window now, or gone
            t0 = jnp.where(go & ~done, t0n + 1, t0n)
        return ms._replace(T=T, t0=t0, tau=tau, b_old=b_old, T_c=T_c, n_c=n_c)

    def _moving_links(self, ms, carry, k, D, R, free, qa, p):
        """Algorithms 4 and 5 on moving links: sending flow (UNsim's, capped by
        the discharge rate from sigma while the constraint lasts) and receiving
        flow (capacity; the congested branch from the exit, once congestion
        there at T can have reached the entry; the coasting state emanating
        from the separating shock). Returns (D, R, exit held by its own
        capacity_out)."""
        jnp, cfg = self.jnp, self.config
        dt, L = cfg.deltat, cfg.link_lengths
        kf = jnp.asarray(k, dtype=cfg.dtype)
        arr, dep = carry.cum_arrival_w, carry.cum_departure_w
        dep_now, arr_now = dep[:, -1], arr[:, -1]
        active = self.mv & (kf + 1 <= ms.tau)
        disch = jnp.maximum((ms.n_sigma + qa * dt * (kf + 1 - ms.sigma) - dep_now) / dt, 0.0)
        D = jnp.where(active, jnp.minimum(D, disch), D)
        link_send = jnp.where(active, jnp.minimum(free, disch), free)
        cap_held = self.mv & (link_send > p.capacity_out + TOL)
        t_w = kf + 1 - self.off_wd
        r_w = (self._at(dep, kf, t_w) + self.params.kappa * L - arr_now) / dt
        t1 = jnp.maximum(ms.T_c, t_w)
        r_s = (self._exit(ms, dep, kf, t1) + self.qs * dt * (kf + 1 - t1) + self.ks * L - arr_now) / dt
        Rm = jnp.minimum(self.link_state.q_star, p.capacity_in)
        Rm = jnp.where(ms.T <= t_w, jnp.minimum(Rm, r_w), Rm)
        Rm = jnp.where(ms.T_c <= kf + 1 - self.off_w, jnp.minimum(Rm, r_s), Rm)
        R = jnp.where(self.mv, jnp.maximum(Rm, 0.0), R)
        return D, R, cap_held

    def _onset(self, ms, carry, k, directed, over, p):
        """Where in this step (a share of it) holding begins: (inflow side,
        exit side) per link. A departure from their Algorithm 7, which takes
        the step's start (plan section 9).

        Inflow side, for each moving link: every receiving constraint active
        by the step's end is taken as the line through its cumulative values
        at the step's start and end, and met with N(x0, k) plus the demand
        directed at the link, no earlier than the constraint's activation.
        The inflow capacity binds from the step's start, as does everything on
        other links. Exit side: the earliest inflow-side onset among the
        overloaded links a link sends to, or the step's start if there is
        none (a merge's priorities). The exit side gives a held link's T."""
        jnp, cfg = self.jnp, self.config
        dt, L = cfg.deltat, cfg.link_lengths
        kf = jnp.asarray(k, dtype=cfg.dtype)
        dep, n0 = carry.cum_departure_w, carry.cum_arrival_w[:, -1]
        need, T = directed * dt, ms.T

        def meet(c0, c1, start):
            gap, closing = c0 - n0, need - (c1 - c0)
            pos = closing > TOL * dt
            th = jnp.where(gap <= 0.0, 0.0, jnp.where(pos, gap / jnp.where(pos, closing, 1.0), INF))
            th = jnp.maximum(th, start - kf)
            return jnp.where(th <= 1.0 + 1e-9, th, INF)

        def look_back(t):  # congested branch from the exit
            return self._at(dep, kf, t - self.off_wd) + self.params.kappa * L

        def coasting(t):  # coasting state from the separating shock
            t1 = jnp.maximum(ms.T_c, t - self.off_wd)
            return self._exit(ms, dep, kf, t1) + self.qs * dt * (t - t1) + self.ks * L

        rate = jnp.minimum(self.link_state.q_star, p.capacity_in)
        th = jnp.where(directed > rate + TOL, 0.0, INF)
        th = jnp.where(T <= kf + 1 - self.off_wd,
                       jnp.minimum(th, meet(look_back(kf), look_back(kf + 1), T + self.off_wd)), th)
        th = jnp.where(ms.T_c <= kf + 1 - self.off_w,
                       jnp.minimum(th, meet(coasting(kf), coasting(kf + 1), ms.T_c + self.off_w)), th)
        th_in = jnp.clip(jnp.where(self.mv & (th < INF / 2), th, 0.0), 0.0, 1.0)
        first = jnp.min(jnp.where(self.adj & over[:, None], th_in[:, None], INF), axis=0)
        return th_in, jnp.where(first < INF / 2, first, 0.0)

    def _drop_from_onset(self, D, R, held, over, directed, qa, qm, th_in, th_out):
        """The node rules of drop="ltm" from the onset instead of the step's
        start: a held link sends D until th_out and q_a after it; an
        overloaded link takes in what is directed at it until th_in and q_m
        after it. Both shares are zero unless a moving link's receiving
        constraint starts to bind within the step."""
        jnp = self.jnp
        D = jnp.where(held, jnp.minimum(D, th_out * D + (1 - th_out) * qa), D)
        R = jnp.where(over, jnp.minimum(R, th_in * directed + (1 - th_in) * qm), R)
        return D, R

    def _moving_update(self, ms, flag, carry, k, held, cap_held, out_veh, onset, send):
        """After the node model: a held link's exit is congested from the
        onset (T, fractional; it sent ``send`` until then), and its outflow is
        held to q_D from the end of this step (sigma), until dissolution sets
        tau. A link held by its own exit capacity is congested from the step's
        start. Congestion leaving the window is summarised in b_old."""
        jnp, cfg = self.jnp, self.config
        Wn, dt = cfg.window_size, cfg.deltat
        kf = jnp.asarray(k, dtype=cfg.dtype)
        dep = carry.cum_departure_w
        hm = self.mv & held
        T = jnp.where(hm | cap_held, jnp.minimum(ms.T, kf), ms.T)
        T_c = jnp.where(cap_held, jnp.minimum(ms.T_c, kf), jnp.where(hm, jnp.minimum(ms.T_c, onset), ms.T_c))
        at_c = dep[:, -1] + jnp.minimum((T_c - kf) * dt * send, out_veh)
        n_c = jnp.where(T_c < ms.T_c, at_c, ms.n_c)
        sigma = jnp.where(hm, kf + 1, ms.sigma)
        n_sigma = jnp.where(hm, dep[:, -1] + out_veh, ms.n_sigma)
        tau = jnp.where(hm, INF, ms.tau)
        leaving = self.mv & (T < kf + 1 - Wn)
        s_a = jnp.maximum(T, kf - Wn)
        b_a = self._at(dep, kf, s_a) - self.qd * dt * s_a
        b_b = dep[:, 1] - self.qd * dt * (kf + 1 - Wn)
        b_old = jnp.where(leaving, jnp.minimum(ms.b_old, jnp.minimum(b_a, b_b)), ms.b_old)
        flag = jnp.where(self.mv, kf + 2 <= tau, flag)
        return MovingState(flag=flag, T=T, t0=ms.t0, sigma=sigma, n_sigma=n_sigma, tau=tau, b_old=b_old,
                           T_c=T_c, n_c=n_c)

    def _duo_step(self, carry, dropped, k, p, fraction_k=None, need=None):
        """One route-choice step (R2): UNsim's DUO step (``duo_simulation_step``)
        with the drop rules of :meth:`step` around its per-destination node
        models (``_duo_commodity_step``), and per-step capacities in ``p``.

        The merging rule needs the demand directed at each outgoing link. With
        route choice it comes from the destination mix of each link's sending
        cohort and the current routes, computed as UNsim computes its turning
        fractions (strict FIFO). Origin demand is not counted, as in :meth:`step`.
        """
        ud, jnp, jax, cfg, ls = self.ud, self.jnp, self.jax, self.config, self.link_state
        dt, Wn = cfg.deltat, cfg.window_size
        fake = ud._make_fake_state(carry, cfg)
        D = ud.compute_demands(Wn, fake, ls, p, cfg)
        R = ud.compute_supplies(Wn, fake, ls, p, cfg)

        # routes: as duo_simulation_step
        link_tt = ud.compute_instantaneous_tt(Wn, fake, ls, p, cfg, method=cfg.tt_method)
        toll = p.toll[:, jnp.minimum(k // cfg.toll_step_size, cfg.n_toll_steps - 1)]
        link_cost = link_tt + toll
        bf_dists, bf_preds, route_cost = jax.lax.cond(
            (k % cfg.route_update_interval) == 0,
            lambda _: self._trees(link_cost) + (link_cost,),
            lambda _: (carry.prev_dists, carry.prev_next_link_ids, carry.prev_link_cost),
            None)
        dists = bf_dists if cfg.use_logit else jax.lax.stop_gradient(bf_dists)
        route_match = ud._duo_route_match(bf_preds, dists, route_cost, p, cfg)
        if self.mix is not None:  # only a share of the drivers looks again (rollout.Batch)
            w, old = self.mix
            route_match = w * route_match + (1 - w) * old

        if need is not None and fraction_k is not None:
            d = D[self.meter_rows]
            floor = jnp.where(d > TOL, need / jnp.where(d > TOL, d, 1.0), 0.0)
            fraction_k = jnp.clip(jnp.maximum(fraction_k, floor), 0.0, 1.0)
        share = 1.0 if fraction_k is None else jnp.ones_like(D).at[self.meter_rows].set(fraction_k)
        wanted = D * share
        if self.drop:
            qa, qm = self.q_accel[:, k], self.q_merge[:, k]
            free = ud.compute_demands(Wn, fake, ls, p._replace(capacity_out=self.no_cap), cfg)
            if self.moving:
                ms = self._dissolve(dropped, carry, k)
                flag = ms.flag & (free > qa + TOL)
                D = jnp.where(~self.mv & flag, jnp.minimum(D, qa), D)
                D, R, cap_held = self._moving_links(ms, carry, k, D, R, free, qa, p)
            else:
                dropped = dropped & (free > qa + TOL)
                D = jnp.where(dropped, jnp.minimum(D, qa), D)
        D = D * share

        ht, ht1 = ud._hist_indices(cfg, k)
        ca_d_cur = carry.cum_arrival_d[ht]
        dep_cur, arr_cur = carry.cum_departure_w[:, -1], carry.cum_arrival_w[:, -1]

        def nodes(D, R):
            return ud._duo_commodity_step(
                k, D, R, fake, dep_cur, arr_cur, ca_d_cur, p, cfg, route_match, carry.cum_arrival_full,
                carry.cum_arrival_d, carry.cum_departure_d_cur, carry.orig_out_d, self.od_cum, self.od_cum_agg,
                self.origin_ids)

        res = nodes(D, R)
        if self.drop:
            held = self.has_next & (res[2] < D - TOL)
            directed = self._directed(D, k, dep_cur, carry, route_match)
            over = directed > R + TOL
            if self.moving:
                th_in, th_out = self._onset(ms, carry, k, directed, over, p)
                send = D
                D, R = self._drop_from_onset(D, R, held, over, directed, qa, qm, th_in, th_out)
            else:
                D = jnp.where(held, jnp.minimum(D, qa), D)
                R = jnp.where(over, jnp.minimum(R, qm), R)
            res = nodes(D, R)
            held = held | (self.has_next & (res[2] < D - TOL))
            if self.moving:
                dropped = self._moving_update(ms, flag | held, carry, k, held, cap_held, dt * res[2], k + th_out, send)
            else:
                dropped = dropped | held
        inflow_d, outflow_d, outflows, new_dq, new_absorbed, cd_new, out_new = res

        new_cum_arr_d = ca_d_cur + dt * inflow_d
        inflow = jnp.sum(inflow_d, axis=1)
        new_cum_arr = arr_cur + dt * inflow
        new_cum_dep = dep_cur + dt * outflows
        carry = ud.ScanCarry(
            cum_arrival_w=jnp.concatenate([carry.cum_arrival_w[:, 1:], new_cum_arr[:, None]], axis=1),
            cum_departure_w=jnp.concatenate([carry.cum_departure_w[:, 1:], new_cum_dep[:, None]], axis=1),
            demand_queue=new_dq, absorbed_count=new_absorbed,
            cum_arrival_full=carry.cum_arrival_full.at[:, ht1].set(new_cum_arr),
            cum_arrival_d=carry.cum_arrival_d.at[ht1].set(new_cum_arr_d),
            cum_departure_d_cur=cd_new, orig_out_d=out_new,
            prev_next_link_ids=bf_preds, prev_dists=dists, prev_link_cost=route_cost)
        out = ud.StepOutput(inflow_rates=inflow, outflow_rates=outflows, demand_queue=new_dq,
                            inflow_d=inflow_d, outflow_d=outflow_d)
        held_veh = dt * jnp.sum(jnp.where(self.has_next, jnp.maximum(wanted - outflows, 0.0), 0.0))
        return carry, dropped, out, held_veh

    def _trees(self, link_cost):
        """Distances and next links to every destination, as UNsim's
        ``bellman_ford_all_dests``, but searched to the end. UNsim stops after
        sqrt(nodes) + 10 links, enough for compact networks; on real districts
        the fastest way can be longer, and trips then took a slower way or
        none (docs/overnight-2026-12-24.md, finding 1). Logit route choice
        keeps UNsim's version, whose distances are differentiable."""
        ud, jnp, jax, cfg = self.ud, self.jnp, self.jax, self.config
        if cfg.use_logit:
            return ud.bellman_ford_all_dests(link_cost, cfg)
        cost = jax.lax.stop_gradient(link_cost)
        far = 1e15
        a, b, n = cfg.link_start_node, cfg.link_end_node, cfg.n_nodes
        ids = jnp.arange(cfg.n_links, dtype=jnp.int32)

        def best_from(dist):  # (dests, nodes) -> (dests, links), (dests, nodes)
            via = dist[:, b] + cost[None, :]
            return via, jnp.full(dist.shape, far, dtype=cfg.dtype).at[:, a].min(via)

        def relax(c):
            dist, _, k = c
            return jnp.minimum(dist, best_from(dist)[1]), dist, k + 1

        d0 = jnp.full((cfg.n_dests, n), far, dtype=cfg.dtype).at[
            jnp.arange(cfg.n_dests), jnp.asarray(cfg.dest_node_ids)].set(0.0)
        dist, _, _ = jax.lax.while_loop(lambda c: jnp.any(c[0] < c[1]) & (c[2] <= n), relax,
                                        (d0, jnp.full_like(d0, 2 * far), 0))
        via, best = best_from(dist)
        good = (via <= best[:, a] + 1e-12) & (via < far)
        nxt = jnp.full(dist.shape, cfg.n_links, dtype=jnp.int32).at[:, a].min(jnp.where(good, ids[None, :], cfg.n_links))
        home = dist <= 0.0  # nowhere to go on to at the destination itself
        return dist, jnp.where(home | (nxt >= cfg.n_links), -1, nxt)

    def _directed(self, D, k, dep_cur, carry, route_match):
        """Demand (veh/s) each link's upstream links direct at it this step."""
        ud, jnp, cfg = self.ud, self.jnp, self.config
        send_d = ud._nonneg(
            ud._fifo_lookup_batch(carry.cum_arrival_full, carry.cum_arrival_d, dep_cur + cfg.deltat * D, k,
                                  follow_rank=False) - carry.cum_departure_d_cur)
        safe_in, valid_in = jnp.maximum(cfg.node_inlinks, 0), cfg.node_inlinks >= 0
        safe_out, valid_out = jnp.maximum(cfg.node_outlinks, 0), cfg.node_outlinks >= 0
        to_out = jnp.einsum("nid,dno->nio", send_d[safe_in] * valid_in[:, :, None], route_match)
        total = jnp.sum(to_out, axis=2, keepdims=True)
        n_out = cfg.node_n_outlinks[:, None, None]
        equal = jnp.where(jnp.arange(cfg.max_out)[None, None, :] < n_out, 1.0 / jnp.maximum(n_out, 1), 0.0)
        tf = jnp.where(total > 1e-10, to_out / jnp.maximum(total, 1e-10), equal)  # (nodes, max_in, max_out)
        flow = D[safe_in] * valid_in  # (nodes, max_in)
        to_link = jnp.einsum("ni,nio->no", flow, tf) * valid_out
        return jnp.zeros(cfg.n_links, dtype=cfg.dtype).at[safe_out.reshape(-1)].add(to_link.reshape(-1))

    def chunk(self, n_steps: int):
        """Jitted: run n_steps from step k0 with fixed meter rates (veh/h),
        per-link speed-limit capacity factors (c(v) / capacity; 1 = no limit)
        and a per-link green mask (0 closes a red signal approach; all ones
        without signals), one for all steps or one per step.
        Returns (carry, dropped, StepOutput stacked, dropped per step)."""
        if n_steps not in self._chunks:
            import jax

            jnp = self.jnp

            def run(carry, dropped, k0, rates, factors, green):
                def body(c, k):
                    carry, dropped = c
                    # speed limits: lanes open x c(v), on both sides of the link
                    lim = factors < 1.0
                    cap = jnp.where(lim, jnp.minimum(self.cap_out[:, k], self.full_cap) * factors, self.cap_out[:, k])
                    cap_in = jnp.where(lim, jnp.minimum(self.cap_in[:, k], self.full_cap) * factors, self.cap_in[:, k])
                    cap = cap.at[self.meter_rows].set(jnp.minimum(cap[self.meter_rows], rates / 3600))
                    cap = jnp.where((green if green.ndim == 1 else green[k - k0]) > 0.5, cap, 0.0)
                    carry, dropped, out, _ = self.step(carry, dropped, k, cap, cap_in_k=cap_in)
                    return (carry, dropped), (out, self.flags(dropped))

                (carry, dropped), (outs, flags) = jax.lax.scan(body, (carry, dropped), k0 + jnp.arange(n_steps))
                return carry, dropped, outs, flags

            self._chunks[n_steps] = jax.jit(run)
        return self._chunks[n_steps]

    def no_metering(self):
        top = self.meter_caps if self.control == "rate" else np.ones(len(self.meter_caps))
        return self.jnp.tile(self.jnp.array(top)[:, None], (1, self.periods))

    def upper(self):
        return self.no_metering()[:, :1]

    def counts(self, x):
        """x: (meters, periods) rates (veh/h) or fractions -> UNsim SimState."""
        return self.counts_and_drops(x)[0]

    def counts_and_drops(self, x):
        """As :meth:`counts`, plus (steps, links) flags: link limited to its
        discharge rate (always False without capacity drop)."""
        s, flags, _ = self.simulate(x)
        return s, flags

    def simulate(self, x):
        """x -> (UNsim SimState, (steps, links) drop flags, (steps,) vehicles
        held at nodes: demand, after meters, that nodes could not pass)."""
        jnp, ud, cfg = self.jnp, self.ud, self.config
        import jax

        T = cfg.tsize
        per_step = jnp.repeat(x, self.steps_per_period, axis=1)[:, :T]
        rate = self.control == "rate"
        cap_out = (self.cap_out.at[self.meter_rows].set(jnp.minimum(self.cap_out[self.meter_rows], per_step / 3600))
                   if rate else self.cap_out)

        def body(c, k):
            carry, dropped = c
            carry, dropped, out, held = self.step(carry, dropped, k, cap_out[:, k], None if rate else per_step[:, k])
            return (carry, dropped), (out, self.flags(dropped), held)

        init = (self.init_carry(), self.init_drop())
        (final, _), (outs, flags, held) = jax.lax.scan(body, init, jnp.arange(T))
        return ud._reconstruct_state(final, outs, cfg), flags, held

    def _loss(self, x, left_penalty_h: float = 1.0):
        """Total time spent (veh-h), defined as in :class:`Run`, plus a charge
        per vehicle still in the network at the horizon."""
        return self._penalised(x, 0.0, left_penalty_h)[1]

    def _penalised(self, x, hold_weight, left_penalty_h: float = 1.0):
        """(loss + hold_weight x vehicle-hours held at nodes, loss). The
        penalty is on queues held by the road rather than by meters."""
        jnp = self.jnp
        s, _, held = self.simulate(x)
        T, h = self.config.tsize, self.e.dt / 3600
        occ = s.cum_arrival[:, :T] - s.cum_departure[:, :T]
        just_in = jnp.diff(jnp.concatenate([jnp.zeros((occ.shape[0], 1)), s.cum_arrival[:, :T]], axis=1), axis=1)
        waiting = jnp.maximum(occ[self.stubs] - just_in[self.stubs], 0.0)
        q = s.demand_queue_history[self.origin_nodes]
        q = jnp.concatenate([jnp.zeros((q.shape[0], 1)), q[:, :-1]], axis=1)
        tts = (occ[self.roads].sum() + waiting.sum() + q.sum()) * h
        left = (s.cum_arrival[:, T] - s.cum_departure[:, T]).sum() + s.demand_queue.sum()
        loss = tts + left_penalty_h * left
        return loss + hold_weight * held.sum() * h, loss

    def horizon(self, n_steps: int):
        """Prediction from a given state, for receding-horizon control.

        Returns jitted ``(single, batch)``. ``single(x, carry, dropped, k0)``
        runs ``n_steps`` from step ``k0`` under fraction plan ``x`` (meters x
        periods, periods counted from k0) and returns (total time spent over
        those steps in veh-h, meter outflow per step in veh/h, meters x
        n_steps). ``batch`` maps the loss alone over a stack of plans. Steps
        past the scenario horizon count nothing. Time spent is counted as in
        :meth:`_loss`, without its charge for vehicles left at the end.
        """
        if self.control != "fraction":
            raise ValueError("horizon prediction takes fraction plans")
        cache = self.__dict__.setdefault("_horizons", {})
        if n_steps not in cache:
            import jax

            jnp, cfg = self.jnp, self.config
            T, h = cfg.tsize, self.e.dt / 3600

            def single(x, carry, dropped, k0):
                per_step = jnp.repeat(x, self.steps_per_period, axis=1)[:, :n_steps]

                def body(c, i):
                    carry, dropped = c
                    k = jnp.minimum(k0 + i, T - 1)
                    arr, dep = carry.cum_arrival_w, carry.cum_departure_w
                    occ = arr[:, -1] - dep[:, -1]
                    just_in = arr[:, -1] - arr[:, -2]
                    spent = (occ[self.roads].sum() + jnp.maximum(occ[self.stubs] - just_in[self.stubs], 0.0).sum()
                             + carry.demand_queue[self.origin_nodes].sum()) * h
                    carry, dropped, out, _ = self.step(carry, dropped, k, self.cap_out[:, k], per_step[:, i])
                    live = (k0 + i) < T
                    return (carry, dropped), (jnp.where(live, spent, 0.0), out.outflow_rates[self.meter_rows] * 3600)

                _, (spent, released) = jax.lax.scan(body, (carry, dropped), jnp.arange(n_steps))
                return spent.sum(), released.T

            cache[n_steps] = (jax.jit(single),
                              jax.jit(jax.vmap(lambda x, c, d, k: single(x, c, d, k)[0], in_axes=(0, None, None, None))))
        return cache[n_steps]

    def released(self, x) -> np.ndarray:
        """Flow (veh/h) each meter released per control period under plan x."""
        dep = np.array(self.counts(self.jnp.asarray(x)).cum_departure)[np.array(self.meter_rows)]
        k = self.steps_per_period
        T = (dep.shape[1] - 1) // k * k
        return (dep[:, k:T + 1:k] - dep[:, 0:T:k]) * 3600 / (k * self.e.dt)


def optimise(model: JaxModel, iterations: int = 300, lr: float | None = None, start: float = 0.99, x0=None):
    """Projected Adam on the meter plan, from just below no metering (off the
    min() tie) or from plan ``x0``. Returns (best plan, best loss, loss
    history, seconds). The best plan is kept, not the last: with a capacity
    drop the loss jumps where links switch, and descent can step off a good
    plan (docs/ltm-capacity-drop-s2.md, finding 4)."""
    jnp = model.jnp
    if lr is None:
        lr = 25.0 if model.control == "rate" else 0.02
    top = model.upper()
    x = model.no_metering() * start if x0 is None else jnp.asarray(x0)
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


def optimise_cma(model: JaxModel, evaluations: int = 12800, popsize: int = 32, sigma0: float = 0.2,
                 start: float = 0.9, seed: int = 1):
    """CMA-ES (Hansen, 2016; the ``cma`` package) on a fraction plan, each
    generation evaluated in one batched JAX call. Zeroth order, so it sees
    the jumps a capacity drop puts in the loss, which gradients miss (Suh et
    al., 2022); use it on coarse plans (about a hundred numbers) and polish
    the result with :func:`optimise`. Returns (best plan, best loss, best
    loss per generation, seconds)."""
    import cma

    if model.control != "fraction":
        raise ValueError("optimise_cma works on fraction plans")
    shape = tuple(model.no_metering().shape)
    es = cma.CMAEvolutionStrategy(np.full(int(np.prod(shape)), start), sigma0,
                                  {"bounds": [0, 1], "popsize": popsize, "seed": seed, "verbose": -9,
                                   "maxfevals": evaluations})
    history = []
    t0 = time.perf_counter()
    while not es.stop():
        X = np.array(es.ask())
        f = np.array(model.batch_loss(model.jnp.asarray(X.reshape((len(X),) + shape))))
        es.tell(list(X), f.tolist())
        history.append(float(es.result.fbest))
    return np.array(es.result.xbest).reshape(shape), float(es.result.fbest), history, time.perf_counter() - t0


def refine(plan: np.ndarray, from_period_s: float, model: JaxModel):
    """A plan on a coarser control period, repeated onto ``model``'s periods."""
    k = int(round(from_period_s / (model.steps_per_period * model.e.dt)))
    return model.jnp.asarray(np.repeat(np.asarray(plan), k, axis=1)[:, : model.periods])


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


def _keep_route_trees(W, every: int) -> None:
    """Make a DUO world keep its route trees between ``exec_simulation`` calls.

    UNsim's pure-Python DUO loop starts every call without trees and computes
    them at once, so stepping one step at a time would re-route every step.
    Here the trees computed at the first step of each update period are
    reused until the next period, as one uninterrupted run would do.
    """
    compute = W._duo_shortest_trees
    memo: dict[int, object] = {}

    def trees(t_seconds):
        period = int(W.T) // every
        if period not in memo:
            memo.clear()
            memo[period] = compute(t_seconds)
        return memo[period]

    W._duo_shortest_trees = trees
