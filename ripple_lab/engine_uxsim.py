"""UXsim engine: run Ripple scenario files on UXsim (mesoscopic).

UXsim (Seo, https://github.com/toruseo/UXsim, MIT) is Ripple Lab's
mesoscopic engine (roadmap section 4, L0): Newell's simplified car-following
on platoons of ``deltan`` vehicles, with dynamic user-optimum route choice.
Phase 2 uses it as the speed reference and as the cross-engine yardstick of
E3 (docs/phase2-plan-world-model.md). Plan, declared tests and results:
docs/uxsim-adapter.md.

The scenario is read through the UNsim engine's parser (as the SUMO adapter
does), so pieces, demand rates, closures, meters, signals, speed levers and
merge priorities are identical. What the converter does:

* One UXsim link per UNsim piece; ramps keep their scenario length, and
  their waiting vehicles are measured as N_U(t - L/u) - N_D(t).
* UXsim's diagram is global: capacity follows from u, the jam density and
  one reaction time. The reaction time is the smallest that reproduces some
  link's capacity, so that link class gets exactly the UNsim triangular
  diagram; every other link is capped to its capacity with ``capacity_out``
  and ``capacity_in`` (same u, jam density and capacity; steeper wave).
* ``fixed_splits`` on diverge-only networks become origin-destination
  demand along each path from an origin to a sink (each sink reached by one
  path only). With turning fractions at general nodes, each platoon gets a
  full route (``enforce_route``), built in departure order: at every node it
  takes the outgoing link most owed for the link it arrives on.
* ``dynamic_user_optimum`` runs UXsim's DUO with the scenario's update
  interval, weight 1 and no noise.
* Lane closures cap the closed pieces; ramp meters set the ramp's
  ``capacity_out`` each control period.
* Signals run the same :class:`~ripple_lab.signals.SignalState` machine as
  UNsim, on the parser's step (1 s by default with signals); red and the
  intergreen set ``capacity_out = 0`` on the approach's last piece. UXsim is
  then stepped one step at a time, with platoons of one vehicle.
* Speed limits change the free speed of the lever's pieces, which gives
  c(v) with the same wave speed; the slower crossing is simulated (UNsim
  reports it separately as ``limit_delay_veh_h``).
* Controllers see the same :class:`~ripple_lab.engine_unsim.Observation`
  as on UNsim (densities, ramp queues, stop-line queues and arrivals, link
  vehicles, signal states, origin queues).

Refused: the capacity drop (UXsim has none) unless
``ignore_capacity_drop=True``, and the logit and multipoint route-choice
variants.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .engine_unsim import RAMPS, SEP, Controller, Engine, Observation, Piece
from .scenario import ScenarioError


def version() -> str:
    import uxsim

    return uxsim.__version__


def cpp_available() -> bool:
    """Whether the installed UXsim wheel carries its compiled C++ engine."""
    try:
        from uxsim import uxsim_cpp  # noqa: F401
    except ImportError:
        return False
    return True


def lane_tau(pc: Piece, jam_per_km: float) -> float:
    """Reaction time per lane (s) at which UXsim's diagram has the piece's
    capacity: q = u / (tau u + 1/kappa) solved for tau."""
    q, u, kappa = pc.lane_capacity / 3600, pc.free_speed / 3.6, jam_per_km / 1000
    return 1 / q - 1 / (u * kappa)


def natural_lane_capacity(pc: Piece, jam_per_km: float, tau: float) -> float:
    """UXsim's capacity per lane (veh/h) for a piece at reaction time tau."""
    u, kappa = pc.free_speed / 3.6, jam_per_km / 1000
    return 3600 * u / (tau * u + 1 / kappa)


class UxsimEngine:
    """A scenario compiled for UXsim. Build once; every run gets a fresh world.

    ``cpp`` selects UXsim's C++ engine (``World(cpp=True)``), ``threads`` its
    thread count (C++ only; -1 for all cores). ``deltan`` is the platoon size
    (default 5, or 1 with signals). ``demand_dt_s`` is the step of the UNsim
    parser (demand rates, signal timing): default 10 s, or 1 s with signals.
    ``cap_signal_approaches`` caps signal approaches at their capacity while
    green (a post-hoc sensitivity, docs/uxsim-adapter.md 5.5; off by default:
    green restores the piece's base outflow cap, as every other piece has).
    """

    def __init__(self, sc: dict, deltan: int | None = None, cpp: bool = True, threads: int = 1,
                 horizon_s: float | None = None, ignore_capacity_drop: bool = False,
                 demand_dt_s: float | None = None, cap_signal_approaches: bool = False):
        has_signals = any(lv.get("type") == "signal" for lv in sc.get("levers", []))
        if demand_dt_s is None:
            demand_dt_s = 1.0 if has_signals else 10.0
        if deltan is None:
            deltan = 1 if has_signals else 5
        e = Engine(sc, dt_s=demand_dt_s, horizon_s=horizon_s)
        self.e, self.sc = e, sc
        self.deltan, self.cpp, self.threads = int(deltan), bool(cpp), int(threads)
        if e.capacity_drop and not ignore_capacity_drop:
            raise ScenarioError("UXsim has no capacity drop; pass ignore_capacity_drop=True to run without it")
        self.capacity_drop_ignored = bool(e.capacity_drop)
        if e.route_choice not in ("fix", "duo"):
            raise ScenarioError(f"UXsim's route choice has no {e.route_choice!r} variant")
        b = sc["behaviour"]
        self.duo_weight = 1.0  # share of the drivers who choose anew at an update
        self.duo_update_s = float(b.get("update_interval_s", 300)) if e.route_choice == "duo" else 1e9

        # one global reaction time; cap the links whose natural capacity exceeds theirs
        self.jam = {pc.name: float(e.links[pc.link_id].get("rpl_jam_density", 150.0)) for pc in e.all_pieces}
        taus = {pc.name: lane_tau(pc, self.jam[pc.name]) for pc in e.all_pieces}
        self.tau = min(taus.values())
        if self.tau <= 0:
            raise ScenarioError("no positive reaction time reproduces the link capacities")
        self.dt = self.tau * self.deltan
        self.capped = {pc.name for pc in e.all_pieces if taus[pc.name] > self.tau * (1 + 1e-9)}
        self.natural = {pc.name: natural_lane_capacity(pc, self.jam[pc.name], self.tau) for pc in e.all_pieces}
        self.tsize = int(e.tsize * e.dt / self.dt)
        # signal approaches: per lever and stage, the UXsim links (last pieces) it opens
        self.signal_links = {lv: [[e.pieces[l][-1].name for l in st] for st in spec.stages]
                             for lv, spec in e.signals.items()}
        # sensitivity: cap signal approaches at their capacity while green
        # (UXsim's default outflow cap is twice the capacity, and the vehicle
        # behind does not follow one that has crossed into the next link, so
        # an uncapped stop line can discharge a queue above saturation flow)
        self.cap_signal_approaches = bool(cap_signal_approaches)
        self.signal_pieces = ({n for stages in self.signal_links.values() for names in stages for n in names}
                              if cap_signal_approaches else set())

        # demand: with turning fractions at general nodes each platoon gets a
        # route; otherwise origin-destination rows
        self.routed = e.route_choice == "fix" and bool(e.turning)
        if self.routed:
            total: dict[str, np.ndarray] = {}
            for o, _, rate in e.origins:
                total[o] = total.get(o, 0.0) + rate
            self.od = [(o, None, rate) for o, rate in total.items()]
        elif e.route_choice == "fix":
            self.od = []
            for o, _, rate in e.origins:
                by_sink: dict[str, float] = {}
                for sink, p in self._paths(o):
                    if sink in by_sink:
                        raise ScenarioError(f"fixed splits: {sink!r} is reached from {o!r} by more than one path")
                    by_sink[sink] = p
                self.od += [(o, sink, rate * p) for sink, p in by_sink.items() if p > 0]
        else:
            self.od = [(o, d, rate) for o, d, rate in e.origins]
        self._platoons = self._make_platoons()
        steps: dict[str, list[int]] = {o: [] for o in e.origin_nodes}
        for o, _, t, _ in self._platoons:
            steps[o].append(int(t // self.dt))
        self.platoon_steps = {o: np.array(sorted(v), int) for o, v in steps.items()}

    # ------------------------------------------------------------------ building
    def _paths(self, origin: str) -> list[tuple[str, float]]:
        """Fixed splits: (sink, product of the diverge shares) for every path
        from an origin node to a node with no outgoing links."""
        e, out = self.e, []

        def walk(node, p, depth):
            if depth > len(e.links):
                raise ScenarioError("fixed splits: the network has a cycle")
            outs = e.out_links[node]
            if not outs:
                out.append((node, p))
                return
            ratios = e.diverge.get(node)
            for l in outs:
                share = ratios[e.pieces[l][0].name] if ratios else 1.0
                if share > 0:
                    walk(e.links[l]["to_node_id"], p * share, depth + 1)

        walk(origin, 1.0, 0)
        return out

    def _shares(self, node: str, came_from: str | None) -> dict[str, float]:
        """Turning shares (by scenario link) out of a node for a platoon
        arriving on ``came_from``, or starting there (None)."""
        e = self.e
        outs = e.out_links[node]
        if came_from is not None:
            return {m: e.turn.get((came_from, m), 0.0) for m in outs}
        if len(outs) == 1:
            return {outs[0]: 1.0}
        ratios = e.diverge.get(node)
        if not ratios:
            raise ScenarioError(f"origin {node!r} has several outgoing links and no shares for trips starting there")
        return {m: ratios[e.pieces[m][0].name] for m in outs}

    def _make_platoons(self) -> list[tuple[str, str | None, float, list[str] | None]]:
        """(origin, destination, departure time s, route or None) of every
        platoon, in departure order: one each time a row's cumulative demand
        passes a multiple of deltan. Routed platoons take, at each node, the
        outgoing link most owed for the link they arrive on (share x platoons
        so far - platoons sent), so every turning share holds within one
        platoon per incoming link."""
        e, raw = self.e, []
        for o, dest, rate in self.od:
            edges = np.arange(len(rate) + 1) * e.dt
            cum = np.concatenate([[0.0], np.cumsum(rate * e.dt)])
            n = int(math.floor(cum[-1] / self.deltan + 1e-9))
            if n:
                targets = self.deltan * np.arange(1, n + 1)
                raw += [(o, dest, float(t)) for t in np.interp(targets, cum, edges)]
        raw.sort(key=lambda p: p[2])
        if not self.routed:
            return [(o, d, t, None) for o, d, t in raw]
        self.sent: dict[tuple[str, str | None], dict[str, int]] = {}
        limit = 10 * len(e.all_pieces)
        out = []
        for o, _, t in raw:
            node, came, route = o, None, []
            while e.out_links[node]:
                shares = self._shares(node, came)
                sent = self.sent.setdefault((node, came), {m: 0 for m in shares})
                n_next = sum(sent.values()) + 1
                m = max((m for m in shares if shares[m] > 0), key=lambda m: shares[m] * n_next - sent[m])
                sent[m] += 1
                route += [pc.name for pc in e.pieces[m]]
                came, node = m, e.links[m]["to_node_id"]
                if len(route) > limit:
                    raise ScenarioError(f"fixed splits: a route from {o!r} does not reach a sink")
            out.append((o, node, t, route))
        return out

    def platoons(self) -> list[tuple[str, str | None, float, list[str] | None]]:
        """(origin, destination, departure time s, route or None) of every platoon."""
        return list(self._platoons)

    def world(self):
        """A fresh, finalised UXsim World for one run."""
        import uxsim

        e = self.e
        kw = dict(name=self.sc.get("name", ""), deltan=self.deltan, reaction_time=self.tau,
                  duo_update_time=self.duo_update_s, duo_update_weight=self.duo_weight, duo_noise=0.0,
                  tmax=self.tsize * self.dt, print_mode=0, save_mode=0, show_mode=0, show_progress=0,
                  random_seed=0, vehicle_logging_timestep_interval=-1, cpp=self.cpp)
        if self.cpp:
            kw["threads"] = self.threads
        W = uxsim.World(**kw)
        xy = {n["node_id"]: (n.get("x_coord", 0.0), n.get("y_coord", 0.0)) for n in self.sc["node"]}
        for node, (x, y) in xy.items():
            W.addNode(node, x, y)
        for l in self.sc["link"]:
            pcs = e.pieces[l["link_id"]]
            (x0, y0), (x1, y1) = xy[l["from_node_id"]], xy[l["to_node_id"]]
            for k in range(1, len(pcs)):
                f = k / len(pcs)
                W.addNode(f"{l['link_id']}{SEP}n{k}", x0 + f * (x1 - x0), y0 + f * (y1 - y0))
            ends = [l["from_node_id"]] + [f"{l['link_id']}{SEP}n{k}" for k in range(1, len(pcs))] + [l["to_node_id"]]
            for k, pc in enumerate(pcs):
                cap = self.base_capacity(pc)
                W.addLink(pc.name, ends[k], ends[k + 1], length=self.piece_length_km(pc) * 1000,
                          free_flow_speed=pc.free_speed / 3.6, jam_density_per_lane=self.jam[pc.name] / 1000,
                          number_of_lanes=pc.lanes, merge_priority=e.priority[pc.name],
                          capacity_out=cap, capacity_in=cap)
        # one platoon per step it departs in (UXsim's adddemand restarts its
        # count in every window, which loses the remainder of short windows),
        # in a one-step window around that step so float rounding of the
        # window ends cannot lose or double it
        for o, dest, t, route in self._platoons:
            k = int(t // self.dt)
            W.adddemand(o, dest, (k + 0.5) * self.dt, (k + 1.5) * self.dt,
                        flow=self.deltan / self.dt * (1 + 1e-9))
            if route is not None:
                next(reversed(W.VEHICLES.values())).enforce_route(route)
        W.finalize_scenario()
        return W

    def piece_length_km(self, pc: Piece) -> float:
        """Ramps keep their scenario length (the UNsim engine makes them points)."""
        return float(self.e.links[pc.link_id]["length"]) / len(self.e.pieces[pc.link_id])

    def base_capacity(self, pc: Piece) -> float | None:
        """veh/s cap a piece carries with no event (None: uncapped)."""
        return pc.lanes * pc.lane_capacity / 3600 if pc.name in self.capped else None

    def _open_capacity(self, pc: Piece) -> float:
        """capacity_out of a piece with no event (uncapped: twice its natural capacity)."""
        cap = self.base_capacity(pc)
        if pc.name in self.signal_pieces:
            return pc.lanes * pc.lane_capacity / 3600
        return cap if cap is not None else 2 * self.natural[pc.name] * pc.lanes / 3600

    # ------------------------------------------------------------------ running
    def run(self, controller: Controller | None = None, control_period_s: float = 60.0,
            chunk_s: float | None = None) -> "UxsimRun":
        """Simulate. ``controller`` returns meter rates (veh/h), speed limits
        (km/h) or signal stages by lever_id, called every ``control_period_s``;
        levers it leaves out keep their last value. With signals the run
        advances one UXsim step at a time; otherwise from one change
        (closure, control step, chunk) to the next."""
        from .signals import SignalState

        e = self.e
        W = self.world()
        link = {lk.name: lk for lk in W.LINKS}
        meter = {lv: e.piece_of[name].lanes * e.piece_of[name].lane_capacity for lv, name in e.meters.items()}
        limits, applied = e.no_limits(), {}
        sig = {lv: SignalState.start(sp) for lv, sp in e.signals.items()}
        requests: dict[str, int] = {}
        shown = {lv: 0 for lv in e.signals}
        was_green = {lv: None for lv in e.signals}  # stage green in the previous UXsim step
        calls = 0  # parser steps the signals have taken
        # UXsim steps at which something changes
        if e.signals:
            marks = set(range(self.tsize))
        else:
            marks = {0}
            for _, start, end, _ in e.closures:
                marks |= {int(round(start / self.dt)), int(round(end / self.dt))}
            step = control_period_s if controller is not None else chunk_s
            if step:
                marks |= {int(round(t / self.dt)) for t in np.arange(0.0, self.tsize * self.dt, step)}
        marks = sorted(k for k in marks if 0 <= k < self.tsize) + [self.tsize]
        next_control = 0.0
        meter_rec, limit_rec, green_rec = [], [], []
        t0 = time.perf_counter()
        for ka, kb in zip(marks[:-1], marks[1:]):
            t = ka * self.dt
            closed = e.lanes_at(t + 0.5 * self.dt)  # mid-step: marks are rounded to UXsim steps
            for pc in e.all_pieces:
                if pc.facility in RAMPS:
                    continue
                cap = self._open_capacity(pc)
                if pc.name in closed:
                    cap = closed[pc.name] * e.closed_lane_capacity(pc, closed[pc.name], False) / 3600
                link[pc.name].capacity_out = link[pc.name].capacity_in = cap
            obs = None

            def control(t_ctrl):
                nonlocal obs, next_control
                if controller is None or t_ctrl < next_control - 1e-9:
                    return
                if obs is None:
                    obs = self.observe(W, ka, sig)
                obs.t_s, obs.signals = t_ctrl, e.signal_states(sig)
                acts = controller(obs)
                meter.update({k: float(v) for k, v in acts.items() if k in e.meters})
                limits.update({k: float(v) for k, v in acts.items() if k in e.speed_levers})
                requests.update({k: int(v) for k, v in acts.items() if k in e.signals})
                next_control = t_ctrl + control_period_s

            # signals: controller and state machines on the parser's step, up
            # to this UXsim step's start (the step's state holds through it)
            if e.signals:
                j = int(math.floor(t / e.dt + 1e-9))
                while calls <= j:
                    control(calls * e.dt)
                    for lv, spec in e.signals.items():
                        g = sig[lv].step(spec, requests.get(lv))
                        shown[lv] = -1 if g is None else g
                    calls += 1
            else:
                control(t)
            for lv, rate in meter.items():
                pc = e.piece_of[e.meters[lv]]
                link[pc.name].capacity_out = float(np.clip(rate, 0.0, pc.lanes * pc.lane_capacity)) / 3600
            # speed limits: limited pieces take the limit as their free speed
            limited = e.limits_by_piece(limits)
            for name in set(applied) | set(limited):
                v = limited.get(name, e.piece_of[name].free_speed)
                if applied.get(name) != v:
                    link[name].change_free_flow_speed(v / 3.6)
                    applied[name] = v
            # red and intergreen: the approach's last piece discharges nothing;
            # with capped approaches, the first platoon of a green may leave
            # at once (capacity_out_remain would otherwise start from zero)
            if e.signals:
                for lv, stages in self.signal_links.items():
                    for k, names in enumerate(stages):
                        for name in names:
                            if k != shown[lv]:
                                link[name].capacity_out = 0.0
                                link[name].capacity_out_remain = 0.0
                            elif was_green[lv] != k and self.cap_signal_approaches:
                                lanes = e.piece_of[name].lanes
                                link[name].capacity_out_remain = max(link[name].capacity_out_remain,
                                                                     float(self.deltan * lanes))
                    was_green[lv] = shown[lv]
                green_rec.append([shown[lv] for lv in e.signals])
            meter_rec.append((t, [meter[k] for k in e.meters]))
            limit_rec.append((t, [limits[k] for k in e.speed_levers]))
            if kb >= self.tsize:
                W.exec_simulation()
            else:
                _advance(W, kb - ka)
        seconds = time.perf_counter() - t0
        run = self._collect(W, seconds, meter_rec)
        run.limits = limit_rec
        run.green = np.array(green_rec, int) if e.signals else None
        return run

    def run_plain(self) -> "UxsimRun":
        """One uninterrupted simulation, timed (no controller, events or signals)."""
        if self.e.closures or self.e.signals:
            raise ValueError("run_plain has no events or signals; use run()")
        W = self.world()
        t0 = time.perf_counter()
        W.exec_simulation()
        return self._collect(W, time.perf_counter() - t0, [])

    def _collect(self, W, seconds: float, meter_rec) -> "UxsimRun":
        e = self.e
        names = [pc.name for pc in e.all_pieces]
        link = {lk.name: lk for lk in W.LINKS}
        T = self.tsize
        arr = np.array([_upto(link[n].cum_arrival, T) for n in names])
        dep = np.array([_upto(link[n].cum_departure, T) for n in names])
        gen = {o: np.zeros(T) for o in e.origin_nodes}
        ended = {o: np.zeros(T) for o in e.origin_nodes}  # trips ending at an origin node
        for veh in W.VEHICLES.values():
            k = int(veh.departure_time)
            o = veh.orig.name
            if k < T and o in gen:
                gen[o][k] += self.deltan
            k_end, d = int(veh.arrival_time), veh.dest.name
            if 0 <= k_end < T and d in ended:
                ended[d][k_end] += self.deltan
        gen = {o: np.cumsum(g) for o, g in gen.items()}
        ended = {o: np.cumsum(g) for o, g in ended.items()}
        return UxsimRun(self, arr, dep, gen, ended, seconds=seconds, meters=meter_rec)

    def observe(self, W, T: int, sig: dict | None = None) -> Observation:
        """What a controller sees at step T (oracle), as on UNsim."""
        e = self.e
        link = {lk.name: lk for lk in W.LINKS}
        # Python mode grows the curves step by step (empty before the first
        # step); C++ mode preallocates them. Read both as length T + 1.
        ca = {n: _upto(link[n].cum_arrival, T + 1) for n in link}
        cd = {n: _upto(link[n].cum_departure, T + 1) for n in link}
        Tm = max(T - 1, 0)

        def back(pc):  # free-flow crossing of a piece, in UXsim steps
            return self.piece_length_km(pc) / pc.free_speed * 3600 / self.dt

        density = {}
        for pc in e.all_pieces:
            if pc.facility in RAMPS:
                continue
            density[pc.name] = (ca[pc.name][Tm] - cd[pc.name][Tm]) / self.piece_length_km(pc) / pc.lanes
        waiting, demand = {}, {}
        rate_of = {o: r for o, _, r in e.origins}
        k_demand = min(int(T * self.dt / e.dt), e.tsize - 1)
        for lever, name in e.meters.items():
            pc = e.piece_of[name]
            waiting[lever] = max(_at(ca[name], Tm - back(pc)) - cd[name][Tm], 0.0)
            r = rate_of.get(e.ramp_origin_of[lever])
            demand[lever] = float(r[k_demand] * 3600) if r is not None else 0.0
        # per road link: stop-line queue N_U(t - L/u) - N_D(t), the flow
        # reaching the stop line in the last step, and vehicles on the link
        queue, arrival, vehicles = {}, {}, {}
        for l in e.road_links:
            q = v = 0.0
            for pc in e.pieces[l]:
                reached = _at(ca[pc.name], Tm - back(pc))
                q += max(reached - cd[pc.name][Tm], 0.0)
                v += ca[pc.name][Tm] - cd[pc.name][Tm]
            last = e.pieces[l][-1]
            arrival[l] = (reached - _at(ca[last.name], Tm - back(last) - 1)) / self.dt * 3600
            queue[l], vehicles[l] = q, v
        return Observation(T * self.dt, density, waiting, demand, link_queue=queue, link_arrival=arrival,
                           link_vehicles=vehicles, signals=e.signal_states(sig or {}),
                           origin_queue=self._origin_queue(W, ca, Tm))

    def _origin_queue(self, W, ca: dict, Tm: int) -> dict[str, float]:
        """Vehicles generated at each origin and not yet entered. Pure
        sources read the cumulative curves; origins with incoming links
        count their waiting vehicles."""
        e, out = self.e, {}
        slow = [o for o in e.origin_nodes if e.in_links[o]]
        for o in e.origin_nodes:
            if o in slow:
                continue
            gen = self.deltan * int(np.searchsorted(self.platoon_steps[o], Tm, side="right"))
            entered = sum(ca[e.pieces[l][0].name][Tm] for l in e.out_links[o])
            out[o] = max(gen - entered, 0.0)
        if slow:
            counts = {o: 0.0 for o in slow}
            for veh in W.VEHICLES.values():
                if veh.state == "wait" and veh.orig.name in counts:
                    counts[veh.orig.name] += self.deltan
            out.update(counts)
        return out


def _advance(W, n: int) -> None:
    """Simulate n UXsim steps. The C++ wrapper (1.15.1) passes its last step
    to the engine as a time, end_ts x DELTAT, which the engine floors back
    to a step; float rounding can give end_ts - 1 (step 31 at DELTAT = 1.52 s),
    and then nothing runs and the world stays at that step. Call the C++ loop
    with the end half a step later instead."""
    if hasattr(W, "_cpp_world"):
        end_ts = min(W.T + n - 1, W.TSIZE)
        W._cpp_world.main_loop(-1.0, (end_ts + 0.5) * W.DELTAT)
        W._sync_from_cpp()
        W.T = W._cpp_world.timestep
        W.TIME = W.T * W.DELTAT
        if W.T >= W.TSIZE:
            W.simulation_terminated()
        if W.T != end_ts + 1 and W.T < W.TSIZE:
            raise RuntimeError(f"UXsim stepped to {W.T}, not {end_ts + 1}")
    else:
        W.exec_simulation(duration_t2=(n + 0.5) * W.DELTAT)


def _upto(curve, n: int) -> np.ndarray:
    """The first n values of a cumulative curve, held at its last value (0
    if empty) where the run has not reached yet."""
    c = np.asarray(curve, float)[:n]
    if len(c) < n:
        c = np.concatenate([c, np.full(n - len(c), c[-1] if len(c) else 0.0)])
    return c


def _at(curve: np.ndarray, x: float) -> float:
    """A cumulative curve at a fractional step (0 before the start)."""
    if x < 0:
        return 0.0
    lo = int(math.floor(x))
    hi = min(lo + 1, len(curve) - 1)
    return float(curve[lo] + (x - lo) * (curve[hi] - curve[lo]))


@dataclass
class UxsimRun:
    """Cumulative counts from one UXsim run, on UXsim's time grid. Times in
    vehicle-hours; the same metric names as the UNsim engine's ``Run``."""

    engine: UxsimEngine
    arr: np.ndarray  # (pieces, steps) cumulative arrivals, in engine.e.all_pieces order
    dep: np.ndarray  # (pieces, steps) cumulative departures
    generated: dict  # origin node -> (steps,) cumulative vehicles generated
    ended: dict  # origin node -> (steps,) cumulative trips ending there (an origin can be a destination)
    seconds: float = 0.0
    meters: list = field(default_factory=list)  # (time s, meter rates veh/h)
    metrics: dict = field(default_factory=dict)
    limits: list = field(default_factory=list)  # (time s, speed limits km/h by speed lever)
    green: np.ndarray | None = None  # (marks, signals) green stage per stepped segment, -1 in the intergreen

    def __post_init__(self):
        ue, e = self.engine, self.engine.e
        h = ue.dt / 3600
        self.row = {pc.name: i for i, pc in enumerate(e.all_pieces)}
        occ = self.arr - self.dep
        road = [self.row[pc.name] for pc in e.all_pieces if pc.facility not in RAMPS]
        ramp_wait = 0.0
        for pc in e.all_pieces:
            if pc.facility in RAMPS:
                i = self.row[pc.name]
                back = ue.piece_length_km(pc) / pc.free_speed * 3600 / ue.dt
                lagged = np.array([_at(self.arr[i], k - back) for k in range(self.arr.shape[1])])
                ramp_wait += float(np.maximum(lagged - self.dep[i], 0.0).sum() * h)
        self.origin_queue = {o: g - self.entered(o) for o, g in self.generated.items()}
        origins = float(sum(np.maximum(q, 0.0).sum() for q in self.origin_queue.values()) * h)
        road_h = float(occ[road].sum() * h)
        left = float(occ[:, -1].sum() + sum(q[-1] for q in self.origin_queue.values()))
        self.metrics = {"total_time_spent_veh_h": road_h + ramp_wait + origins, "road_veh_h": road_h,
                        "ramp_queue_veh_h": ramp_wait, "origin_queue_veh_h": origins,
                        "vehicles_left_at_horizon": left, "capacity_drop_ignored": ue.capacity_drop_ignored}

    def entered(self, origin: str) -> np.ndarray:
        """Cumulative vehicles entering the network at an origin node: flow
        onto its outgoing links, less the through flow from its incoming
        links (arrivals there minus trips that end there)."""
        e = self.engine.e
        into = sum(self.arr[self.row[e.pieces[l][0].name]] for l in e.out_links[origin])
        back = sum((self.dep[self.row[e.pieces[l][-1].name]] for l in e.in_links[origin]), np.zeros_like(into))
        return into - (back - self.ended[origin])

    def _window(self, t0_min: float, t1_min: float) -> tuple[int, int]:
        dt = self.engine.dt
        return int(round(60 * t0_min / dt)), min(int(round(60 * t1_min / dt)), self.arr.shape[1] - 1)

    def link_inflow_veh_h(self, link_id: str, t0_min: float, t1_min: float) -> float:
        """Mean flow entering a scenario link over the window."""
        k0, k1 = self._window(t0_min, t1_min)
        i = self.row[self.engine.e.pieces[link_id][0].name]
        return float((self.arr[i, k1] - self.arr[i, k0]) / ((k1 - k0) * self.engine.dt) * 3600)

    def link_outflow_veh_h(self, link_id: str, t0_min: float, t1_min: float) -> float:
        """Mean flow leaving a scenario link over the window."""
        k0, k1 = self._window(t0_min, t1_min)
        i = self.row[self.engine.e.pieces[link_id][-1].name]
        return float((self.dep[i, k1] - self.dep[i, k0]) / ((k1 - k0) * self.engine.dt) * 3600)

    def link_vehicles(self, link_id: str, t0_min: float, t1_min: float) -> float:
        """Mean number of vehicles on a scenario link over the window."""
        k0, k1 = self._window(t0_min, t1_min)
        rows = [self.row[pc.name] for pc in self.engine.e.pieces[link_id]]
        return float((self.arr[rows, k0:k1] - self.dep[rows, k0:k1]).sum(axis=0).mean())
