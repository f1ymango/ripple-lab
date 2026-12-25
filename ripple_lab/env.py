"""Benchmark environments: Ripple scenarios behind Gymnasium and PettingZoo.

Phase 1, benchmark layer (roadmap: "Gymnasium/PettingZoo-compatible
environment API; published metrics and a leaderboard format"). Design and
known answers: docs/benchmark-format.md.

* :class:`RippleEnv` (Gymnasium): one agent sets every lever of a scenario
  once per control period. The engine is UNsim's JAX step with the LTM
  capacity drop (``Engine.run(drop="ltm")``), so an episode driven by a
  controller gives exactly that controller's ``Engine.run`` result.
* :class:`RippleParallelEnv` (PettingZoo parallel API): one agent per lever,
  each with a local observation, sharing the reward.

Action: one value in [0, 1] per lever, in the order of ``levers``. A meter
releases that share of its ramp's capacity; a speed limit is
``min_speed + a (free speed - min_speed)`` km/h (1 = no limit). A signal is
asked for the stage ``floor(a x stages)``; it obeys through its own minimum
green and intergreen (:class:`~ripple_lab.signals.SignalState`).

Observation (Gymnasium): lane density (veh/km/lane) of every road piece, then
per meter the vehicles waiting and the arriving demand (veh/h), then per
signal the green stage (1 = the first; 0 in the intergreen), seconds of green
so far and the vehicles queued on each approach, then the elapsed share of the
horizon. With signals the step is 1 s and a control period of 5-10 s suits
most controllers.

Reward per period: minus the vehicle-hours spent in it (road, ramps and
origin queues, as ``Run.metrics["total_time_spent_veh_h"]``) and minus the
crossing delay that speed limits add but the LTM does not simulate
(``limit_delay_veh_h``). The episode terminates at the scenario's horizon;
its last ``info["episode"]`` holds the totals and the ramp-storage guardrail
(``storage_excess_veh``: the most vehicles any metered ramp held above its
``rpl_storage``, sampled once per control period).

``reset(seed=..., options={"noise": {...}})`` draws multiplicative demand
noise (``closed_loop.demand_factors``, S4) for that episode; without
``noise`` the episode is deterministic. Needs the ``env`` extra
(gymnasium, pettingzoo).
"""

from __future__ import annotations

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as exc:  # pragma: no cover
    raise ImportError("ripple_lab.env needs the 'env' extra: pip install gymnasium pettingzoo") from exc

from .engine_unsim import RAMPS, Engine, Observation
from .signals import SignalState

MIN_SPEED = 20.0  # km/h, lowest speed limit an action can set


class RippleEnv(gym.Env):
    """A Ripple scenario as a Gymnasium environment (single agent, all levers)."""

    metadata = {"render_modes": []}

    def __init__(self, sc: dict, control_period_s: float = 60.0, storage: bool = False, dt_s: float | None = None,
                 horizon_s: float | None = None):
        if dt_s is None:
            dt_s = 1.0 if any(lv["type"] == "signal" for lv in sc.get("levers", [])) else 10.0
        self.base = Engine(sc, dt_s, horizon_s)
        self.period, self.storage = float(control_period_s), bool(storage)
        e = self.base
        self.levers = list(e.meters) + list(e.speed_levers) + list(e.signals)
        self.approaches = {lv: [l for st in sp.stages for l in st] for lv, sp in e.signals.items()}
        self.road_pieces = [pc.name for pc in e.all_pieces if pc.facility not in RAMPS]
        n_obs = len(self.road_pieces) + 2 * len(e.meters) + sum(2 + len(x) for x in self.approaches.values()) + 1
        self.observation_space = spaces.Box(0.0, np.inf, (n_obs,), np.float64)
        self.action_space = spaces.Box(0.0, 1.0, (len(self.levers),), np.float64)
        self.engine = e
        self._jm = None

    # ---------------------------------------------------------------- helpers
    def _model(self):
        if self._jm is None:
            self._jm = self.engine.jax("rate", self.period, drop=True, storage=self.storage)
        return self._jm

    def act_to_levers(self, action) -> dict[str, float]:
        """Action in [0, 1] per lever -> meter rates (veh/h), limits (km/h) and stages."""
        e = self.engine
        a = np.clip(np.asarray(action, float).reshape(-1), 0.0, 1.0)
        out = {}
        for lv, x in zip(self.levers, a):
            if lv in e.meters:
                pc = e.piece_of[e.meters[lv]]
                out[lv] = float(x * pc.lanes * pc.lane_capacity)
            elif lv in e.signals:
                out[lv] = min(int(x * len(e.signals[lv].stages)), len(e.signals[lv].stages) - 1)
            else:
                v_free = max(e.piece_of[n].free_speed for n in e.speed_levers[lv])
                out[lv] = float(MIN_SPEED + x * (v_free - MIN_SPEED))
        return out

    def levers_to_act(self, values: dict[str, float]) -> np.ndarray:
        """Inverse of :meth:`act_to_levers` (levers not given: no control)."""
        e = self.engine
        a = np.ones(len(self.levers))
        for j, lv in enumerate(self.levers):
            if lv in e.signals:  # a signal not mentioned stays where it is
                a[j] = (values.get(lv, self.signals[lv].target) + 0.5) / len(e.signals[lv].stages)
                continue
            if lv not in values:
                continue
            if lv in e.meters:
                pc = e.piece_of[e.meters[lv]]
                a[j] = values[lv] / (pc.lanes * pc.lane_capacity)
            else:
                v_free = max(e.piece_of[n].free_speed for n in e.speed_levers[lv])
                a[j] = (values[lv] - MIN_SPEED) / (v_free - MIN_SPEED)
        return np.clip(a, 0.0, 1.0)

    def _vector(self, obs: Observation) -> np.ndarray:
        e = self.engine
        x = [obs.lane_density[n] for n in self.road_pieces]
        x += [obs.ramp_waiting[lv] for lv in e.meters] + [obs.ramp_demand[lv] for lv in e.meters]
        for lv in e.signals:
            x += self._signal_view(obs, lv)
        x.append(min(obs.t_s / (e.tsize * e.dt), 1.0))
        return np.maximum(np.asarray(x, np.float64), 0.0)

    def _signal_view(self, obs: Observation, lv: str) -> list[float]:
        stage, inter, green_s = obs.signals[lv]
        return [0.0 if inter else stage + 1.0, green_s] + [obs.link_queue[l] for l in self.approaches[lv]]

    def _observe(self):
        self.observation = self.engine._observe_carry(self.carry, self.k0, self._model(), self.dropped, self.signals)
        return self._vector(self.observation)

    # ---------------------------------------------------------------- API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        noise = (options or {}).get("noise")
        if noise:
            from .closed_loop import demand_factors

            self.engine = self.base.with_demand(demand_factors(self.base, self.np_random, **noise))
            self._jm = None
        elif self.engine is not self.base:
            self.engine, self._jm = self.base, None
        jm = self._model()
        e = self.engine
        n = jm.config.n_links
        self.carry, self.dropped = jm.init_carry(), jm.init_drop()
        self.k0 = 0
        self.meter = np.array([e.piece_of[x].lanes * e.piece_of[x].lane_capacity for x in e.meters.values()])
        self.limits = e.no_limits()
        self.signals = {lv: SignalState.start(sp) for lv, sp in e.signals.items()}
        self._arr = np.zeros(n)  # cumulative arrivals and departures at the start of the next step
        self._dep = np.zeros(n)
        self._last_in = np.zeros(n)  # vehicles that entered each link in the previous step
        self._last_dq = np.zeros(len(e.origin_nodes))  # origin queues after the previous step
        self.totals = {"total_time_spent_veh_h": 0.0, "limit_delay_veh_h": 0.0, "storage_excess_veh": 0.0}
        return self._observe(), {"t_s": 0.0}

    def step(self, action):
        if self.k0 >= self.engine.tsize:
            raise RuntimeError("episode is over; call reset()")
        e, jm, jnp = self.engine, self._model(), self._model().jnp
        values = self.act_to_levers(action)
        for j, lv in enumerate(e.meters):
            self.meter[j] = values[lv]
        self.limits.update({lv: values[lv] for lv in e.speed_levers})
        n = min(jm.steps_per_period, e.tsize - self.k0)
        green = np.ones(jm.config.n_links)
        if e.signals:  # the signals' states do not depend on traffic: a period's greens at once
            green = np.array([e.signal_step(self.signals, {lv: values[lv] for lv in e.signals})[0] for _ in range(n)], float)
        self.carry, self.dropped, outs, _ = jm.chunk(n)(self.carry, self.dropped, self.k0,
                                                        jnp.array(self.meter, dtype=jnp.float64),
                                                        jnp.array(e.limit_factors(self.limits)),
                                                        jnp.array(green))
        tts, delay = self._account(np.array(outs.inflow_rates), np.array(outs.outflow_rates),
                                   np.array(outs.demand_queue)[:, np.array(jm.origin_nodes)])
        self.totals["total_time_spent_veh_h"] += tts
        self.totals["limit_delay_veh_h"] += delay
        self.k0 += n
        terminated = self.k0 >= e.tsize
        obs = self._observe()
        # ramp-storage guardrail, sampled at control periods: worst queue above storage
        excess = max([self.observation.ramp_waiting[lv] - e.meter_storage[lv] for lv in e.meters] + [0.0])
        self.totals["storage_excess_veh"] = max(self.totals["storage_excess_veh"], float(excess))
        info = {"t_s": self.k0 * e.dt, "period_veh_h": tts, "limit_delay_veh_h": delay, "levers": values,
                **({"episode": dict(self.totals)} if terminated else {})}
        return obs, -(tts + delay), terminated, False, info

    def _account(self, inflow, outflow, dq):
        """Vehicle-hours in the steps just run, counted as Run does: vehicles
        on road pieces and waiting on ramp stubs at the start of each step,
        plus origin queues at the start of each step."""
        e, dt = self.engine, self.engine.dt
        h = dt / 3600
        cin, cout = np.cumsum(inflow * dt, axis=0), np.cumsum(outflow * dt, axis=0)
        arr_start = self._arr + np.vstack([np.zeros_like(self._arr), cin[:-1]])  # (steps, links)
        dep_start = self._dep + np.vstack([np.zeros_like(self._dep), cout[:-1]])
        occ = arr_start - dep_start
        just_in = np.vstack([self._last_in, inflow[:-1] * dt])
        waiting = np.maximum(occ - just_in, 0.0)
        q_start = np.vstack([self._last_dq, dq[:-1]])
        tts = (occ[:, e.roads].sum() + waiting[:, e.stubs].sum() + q_start.sum()) * h
        delay = 0.0
        for name, v in e.limits_by_piece(self.limits).items():
            pc = e.piece_of[name]
            delay += (inflow[:, e.index[name]].sum() * dt) * pc.length_km * (1 / v - 1 / pc.free_speed)
        self._arr, self._dep = self._arr + cin[-1], self._dep + cout[-1]
        self._last_in, self._last_dq = inflow[-1] * dt, dq[-1]
        return float(tts), float(delay)


try:
    from pettingzoo import ParallelEnv
except ImportError:  # pragma: no cover
    ParallelEnv = object


class RippleParallelEnv(ParallelEnv):
    """One agent per lever (PettingZoo parallel API), shared reward.

    Local observation: lane density of the lever's ``measure`` pieces (a meter
    without one measures the first road piece after its merge), then for a
    meter its waiting vehicles and arriving demand, for a speed limit the
    lane density of its area pieces, for a signal its stage, seconds of green
    and approach queues; then the elapsed share of the horizon.
    """

    metadata = {"name": "ripple_parallel_v0", "render_modes": []}

    def __init__(self, sc: dict, **kw):
        self.env = RippleEnv(sc, **kw)
        e = self.env.engine
        self.possible_agents = list(self.env.levers)
        self.agents = []
        self._measure: dict[str, list[str]] = {}
        levers = {lv["lever_id"]: lv for lv in sc.get("levers", [])}
        for lv in self.possible_agents:
            segs = levers[lv].get("measure") or []
            pieces = [pc.name for seg in segs for pc in e.pieces_on(seg)]
            if not pieces and lv in e.meters:
                node = e.links[e.piece_of[e.meters[lv]].link_id]["to_node_id"]
                after = [l for l in e.out_links[node] if e.links[l].get("facility_type") not in RAMPS]
                pieces = [e.pieces[after[0]][0].name] if after else []
            self._measure[lv] = pieces
        self._spaces = {lv: spaces.Box(0.0, np.inf, (len(self._local_names(lv)) + 1,), np.float64)
                        for lv in self.possible_agents}
        self._act = {lv: spaces.Box(0.0, 1.0, (1,), np.float64) for lv in self.possible_agents}

    def _local_names(self, lv):
        e = self.env.engine
        extra = (["waiting", "demand"] if lv in e.meters else ["stage", "green"] + self.env.approaches[lv] if lv in e.signals
                 else e.speed_levers[lv])
        return self._measure[lv] + list(extra)

    def observation_space(self, agent):
        return self._spaces[agent]

    def action_space(self, agent):
        return self._act[agent]

    def _local(self):
        o, e = self.env.observation, self.env.engine
        frac = min(o.t_s / (e.tsize * e.dt), 1.0)
        out = {}
        for lv in self.agents:
            x = [o.lane_density[n] for n in self._measure[lv]]
            if lv in e.meters:
                x += [o.ramp_waiting[lv], o.ramp_demand[lv]]
            elif lv in e.signals:
                x += self.env._signal_view(o, lv)
            else:
                x += [o.lane_density[n] for n in e.speed_levers[lv]]
            out[lv] = np.maximum(np.asarray(x + [frac], np.float64), 0.0)
        return out

    def reset(self, seed=None, options=None):
        self.agents = list(self.possible_agents)
        _, info = self.env.reset(seed=seed, options=options)
        return self._local(), {lv: dict(info) for lv in self.agents}

    def step(self, actions):
        a = np.ones(len(self.env.levers))
        for j, lv in enumerate(self.env.levers):
            if lv in actions:
                a[j] = float(np.asarray(actions[lv]).reshape(-1)[0])
        _, r, term, trunc, info = self.env.step(a)
        obs = self._local()
        agents = list(self.agents)
        if term or trunc:
            self.agents = []
        return (obs, {lv: r for lv in agents}, {lv: term for lv in agents}, {lv: trunc for lv in agents},
                {lv: dict(info) for lv in agents})
