"""Many UNsim runs of one network at once, each with its own demand, incidents
and lever settings (docs/e3-world-model.md, "Truth runs").

:class:`Batch` wraps the engine's JAX step (``drop="moving"`` by default) in
one jitted function of plain arrays, so runs that differ only in numbers
share a compilation and can be vectorised. A run's inputs (:class:`Setting`):

* ``level`` (origins x periods, or origins x destinations x periods,
  destinations as in :attr:`Batch.dests`):
  multiplies the scenario's demand;
* ``gate`` (links x periods): share of capacity an entry link may release,
  as a ramp meter does. A gate is not a breakdown: no capacity drop at it;
* ``open_`` (links x periods): share of a link's capacity open, on both of
  its ends: lane closures, speed limits (c(v) / c) and incidents. The
  discharge of a queue behind it drops, as for the engine's lane closures;
* ``shut`` (links x periods, 0 or 1): the link takes nobody in; vehicles on
  it drain;
* ``advice`` (links x periods, seconds): added to the link's cost in drivers'
  route choice only. A shut link carries :data:`AVOID` so drivers divert.

A period is one route-update interval (5 minutes). With neutral settings a
run equals :meth:`Engine.run` (tests/test_rollout.py).
"""

from __future__ import annotations

import copy
from typing import Any, NamedTuple

import numpy as np

from .engine_unsim import INF, RAMPS, Engine

AVOID = 3600.0  # s, added to a shut link's route cost
RECORD_S = 30.0  # curves are recorded every 30 s


class Setting(NamedTuple):
    level: Any
    gate: Any
    open_: Any
    shut: Any
    advice: Any


class Curves(NamedTuple):
    """Cumulative vehicles at every record time, the first at t = 0."""

    arr: Any  # (records, links) entered
    dep: Any  # (records, links) left
    queue: Any  # (records, origins) waiting to enter
    turn: Any  # (records, movements) moved from one link to the next
    tts: Any  # (records,) vehicle-hours spent so far: on links and waiting


def right_of_way(sc: dict, major: float) -> np.ndarray:
    """(links,) the right of the largest road into each junction, major / (1 - major),
    against 1 for the others."""
    into: dict = {}
    for i, l in enumerate(sc["link"]):
        into.setdefault(l["to_node_id"], []).append(i)
    size = [l["lanes"] * l["capacity"] for l in sc["link"]]
    out = np.ones(len(size))
    out[[max(group, key=lambda i: size[i]) for group in into.values()]] = major / (1 - major)
    return out


class Batch:
    """A route-choice scenario compiled for many settings. ``major``: merge
    priority of the largest road into each junction, against 1 - major for the
    others (default: UNsim's equal shares). ``switch``: share of the drivers who
    look at the times again at every route update; the others keep the ways
    they had, junction by junction, as UXsim's ``duo_update_weight``. For runs
    in periods (:attr:`advance`) without shut links, at which the others would
    wait."""

    def __init__(self, sc: dict, dt_s: float = 5.0, horizon_s: float = 3600.0, moving: bool = True,
                 major: float | None = None, switch: float = 1.0):
        self.switch = switch
        self.e = Engine(sc, dt_s, horizon_s)
        if self.e.route_choice == "fix":
            raise ValueError("Batch runs route-choice scenarios")
        if self.e.closures or self.e.meters:
            raise ValueError("give events and levers as a Setting, not in the scenario")
        if major is not None:  # at every junction the road with most capacity goes first (rule 8's sensitivity)
            self.e.priority.update(zip((l["link_id"] for l in sc["link"]), right_of_way(sc, major)))
        self.jm = self.e.jax("rate", 60.0, drop=True, moving=moving)
        jm, e = self.jm, self.e
        self.jax, self.jnp = jm.jax, jm.jnp
        self.links = [l["link_id"] for l in sc["link"]]
        if [e.index[l] for l in self.links] != list(range(len(self.links))):
            raise ValueError("one engine piece per link expected (no physics.cell_length)")
        self.n, self.T = len(self.links), e.tsize
        self.per = e.route_update_steps
        self.periods = -(-self.T // self.per)
        self.every = int(round(RECORD_S / e.dt))
        if self.T % self.every or self.per % self.every:
            raise ValueError("the horizon and the route-update interval must be whole numbers of 30 s records")
        self.origins = e.origin_nodes
        named = {i: name for name, i in e.node_index.items()}
        self.dests = [named[int(i)] for i in np.array(jm.config.dest_node_ids)[:jm.config.n_dests]]
        ends = {l["link_id"]: (l["from_node_id"], l["to_node_id"]) for l in sc["link"]}
        self.moves = [(i, j) for i, a in enumerate(self.links) for j, b in enumerate(self.links)
                      if ends[a][1] == ends[b][0]]
        self.move_in = np.array([i for i, _ in self.moves], int)
        self.move_out = np.array([j for _, j in self.moves], int)
        self.move_node = np.array([e.node_index[ends[self.links[i]][1]] for i, _ in self.moves], int)
        self.origin_rows = [int(np.nonzero(np.array(jm.origin_ids) == e.node_index[o])[0][0]) for o in self.origins]
        self.one = self.jax.jit(self._run)
        self.many = self.jax.jit(self.jax.vmap(self._run))
        # one period (state, setting, period) -> (state, its records): feedback
        # control changes the setting's later periods between calls
        self.advance = self.jax.jit(self._advance)

    def neutral(self) -> Setting:
        one, zero = np.ones((self.n, self.periods)), np.zeros((self.n, self.periods))
        return Setting(np.ones((len(self.origins), self.periods)), one, one.copy(), zero, zero.copy())

    def _recorder(self, s: Setting, mix=None):
        """The scan body of one run: 30 s of engine steps, then a record."""
        jnp, jm, T = self.jnp, self.jm, self.T
        ud, cfg = jm.ud, jm.config
        steps = lambda x: jnp.repeat(x, self.per, axis=-1)[..., :T]  # noqa: E731
        m = copy.copy(jm)  # the engine's step, reading this run's arrays
        m.mix = mix
        rows = jnp.array([self.e.node_index[o] for o in self.origins])
        od = jm.params.od_demand_rate
        level = steps(s.level)
        od = od.at[rows].multiply(level if level.ndim == 3 else level[:, None, :])
        toll = (s.advice + AVOID * s.shut)[:, :cfg.n_toll_steps]
        m.params = jm.params._replace(od_demand_rate=od, demand_rate=jnp.sum(od[:, :cfg.n_dests, :], axis=1), toll=toll)
        m.od_cum, m.od_cum_agg = ud._origin_cumulative_demand(m.params, cfg, jm.origin_ids)
        q = jnp.array(jm.link_state.q_star)[:, None]
        part = steps(s.open_)
        cap = jnp.where(part < 1.0, q * part, INF)
        cap_in = jnp.where(steps(s.shut) > 0.5, 0.0, cap)
        gate = steps(s.gate)
        cap_out = jnp.where(gate < 1.0, jnp.minimum(cap, q * gate), cap)
        m.q_accel = (1 - self.e.capacity_drop) * jnp.minimum(q, cap)
        m.q_merge = (1 - self.e.capacity_drop) * jnp.minimum(q, cap_in)
        h = self.e.dt / 3600
        node_o = jnp.array(jm.origin_nodes)

        def body(c, k):
            carry, dropped, spent, turn = c
            on = carry.cum_arrival_w[:, -1] - carry.cum_departure_w[:, -1]
            spent = spent + (on.sum() + carry.demand_queue[node_o].sum()) * h
            carry, dropped, out, _ = m.step(carry, dropped, k, cap_out[:, k], cap_in_k=cap_in[:, k])
            goes = carry.prev_next_link_ids[:, self.move_node] == jnp.array(self.move_out)[None, :]
            turn = turn + self.e.dt * jnp.sum(out.outflow_d[self.move_in] * goes.T, axis=1)
            return (carry, dropped, spent, turn), None

        def record(c, r):
            c, _ = self.jax.lax.scan(body, c, r * self.every + jnp.arange(self.every))
            carry, _, spent, turn = c
            return c, Curves(carry.cum_arrival_w[:, -1], carry.cum_departure_w[:, -1], carry.demand_queue[node_o], turn, spent)

        return record

    def begin(self):
        """The state of an empty network, for :attr:`advance`."""
        jnp = self.jnp
        start = self.jm.init_carry(), self.jm.init_drop(), jnp.zeros(()), jnp.zeros(len(self.moves))
        return start if self.switch >= 1 else (start, jnp.zeros_like(self._ways(start[0])))

    def _ways(self, carry):
        """Turning shares (destinations, nodes, ways out) of the present routes."""
        jm = self.jm
        return jm.ud._duo_route_match(carry.prev_next_link_ids, carry.prev_dists, carry.prev_link_cost, jm.params, jm.config)

    def _run(self, s: Setting) -> Curves:
        jnp = self.jnp
        if self.switch < 1:
            raise ValueError("switch < 1 runs in periods, by advance")
        _, rec = self.jax.lax.scan(self._recorder(s), self.begin(), jnp.arange(self.T // self.every))
        return Curves(*(jnp.concatenate([jnp.zeros((1,) + x.shape[1:]), x]) for x in rec))

    def _advance(self, state, s: Setting, p):
        n = self.per // self.every
        steps = p * n + self.jnp.arange(n)
        if self.switch >= 1:
            return self.jax.lax.scan(self._recorder(s), state, steps)
        state, old = state
        w = self.jnp.where(p == 0, 1.0, self.switch)  # everyone chooses at the start
        state, rec = self.jax.lax.scan(self._recorder(s, (w, old)), state, steps)
        return (state, w * self._ways(state[0]) + (1 - w) * old), rec
