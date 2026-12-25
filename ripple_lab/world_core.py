"""The conservation core of the world model (docs/e3-world-model.md): an
aggregate link transmission model in single precision.

It tracks vehicles per link, not per destination. Each step moves

    out[i] = send[i] x node share,   move[i -> j] = out[i] x beta[i -> j]

so every vehicle that leaves a link enters another, leaves the network or
stays: vehicles are neither created nor lost whatever ``beta`` and the
capacities are. What an aggregate model cannot know, how drivers split at
junctions, comes in as ``beta`` (one value per movement and period); the
learned part supplies it (:mod:`ripple_lab.world_model`).

Per step, for link i with free-flow and backward-wave delays tf, tw (steps):

* send = min(N_up(t + 1 - tf) - N_dn(t), capacity), at the queue discharge
  rate (1 - drop) x capacity from the step a junction holds the link until
  its queue has gone;
* receive = capacity, and behind a queue at the exit the room it leaves:
  the congested branch and coasting state of the engine's moving-jam model
  (docs/moving-jams-plan.md); a link that must refuse vehicles takes in at
  most the merging rate (1 - drop) x capacity;
* node model: first in, first out per link; where a link cannot take all that
  is directed at it, the links feeding it share it equally up to their
  demand (UNsim's equal merge priorities), found by a few fixed-point rounds.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .engine_unsim import COASTING_SHARE

DROP = 0.1
ROUNDS = 3  # fixed-point rounds of the node model
EPS = 1e-6
NONE = 1e6


class Graph(NamedTuple):
    """Static arrays of one network, or of several laid side by side."""

    tf: Any  # (links,) free-flow delay, steps (>= 1)
    tw: Any  # (links,) delay of the backward wave in a queue, steps
    ts: Any  # (links,) delay of the fastest backward shock, steps
    cap: Any  # (links,) vehicles per step at capacity
    store: Any  # (links,) vehicles at jam density
    coast: Any  # (links,) vehicles when all move in the coasting state
    qs: Any  # (links,) vehicles per step in the coasting state
    origin: Any  # (links,) index of the origin feeding the link, -1 if none
    exit: Any  # (links,) bool: vehicles leaving it leave the network
    mi: Any  # (movements,) from link
    mj: Any  # (movements,) to link
    order: Any  # (movements,) sorted by the link they enter, then the one they leave
    lone: Any  # (movements,) bool: into the only link leaving its junction


def graph(sc: dict, moves_in, moves_out, dt_s: float = 5.0, drop: float = DROP) -> Graph:
    L = sc["link"]
    f = lambda k: np.array([float(l[k]) for l in L])  # noqa: E731
    u, q, kj, km, lanes = f("free_speed"), f("capacity"), f("rpl_jam_density"), f("length"), f("lanes")
    w = q / (kj - q / u)
    # moving jams (docs/moving-jams-plan.md): the congested branch runs from
    # the discharge rate on the free branch to jam; the coasting state is on it
    wd = (1 - drop) * q / (kj - (1 - drop) * q / u)
    ks = q / u + COASTING_SHARE * (kj - q / u)
    qs = wd * (kj - ks)
    ws = np.maximum.reduce([(q - qs) / (ks - q / u), w, wd])  # fastest backward shock
    tails = {l["from_node_id"] for l in L}
    heads = {l["to_node_id"] for l in L}
    origins = list(dict.fromkeys(r["origin_node_id"] for r in sc["demand"]))
    f32 = lambda x: np.asarray(x, np.float32)  # noqa: E731
    return Graph(f32(np.maximum(km / u * 3600 / dt_s, 1.0)), f32(km / wd * 3600 / dt_s), f32(np.maximum(km / ws * 3600 / dt_s, 1.0)),
                 f32(lanes * q * dt_s / 3600), f32(lanes * kj * km), f32(lanes * ks * km), f32(lanes * qs * dt_s / 3600),
                 np.array([origins.index(l["from_node_id"]) if l["from_node_id"] in origins else -1 for l in L], np.int32),
                 np.array([l["to_node_id"] not in tails for l in L]),
                 *movements(moves_in, moves_out, len(L)))


def movements(mi, mj, n: int):
    """(mi, mj, order, lone) of a network's movements."""
    mi, mj = np.asarray(mi, np.int32), np.asarray(mj, np.int32)
    return mi, mj, np.lexsort((mi, mj)).astype(np.int32), np.bincount(mi, minlength=n)[mi] == 1


class State(NamedTuple):
    up: Any  # (window, links) cumulative vehicles entered, last row now
    dn: Any  # (window, links) cumulative vehicles left
    queue: Any  # (origins,) waiting to enter
    held: Any  # (links,) 1 while the link discharges a queue at the dropped rate
    full: Any  # (links,) 1 if the link refused vehicles last step
    age: Any  # (links,) steps since a queue formed at the exit, NONE if there is none
    mark: Any  # (links,) cumulative vehicles left when it formed


def window(g: Graph) -> int:
    return int(np.ceil(max(np.max(g.tf), np.max(g.tw)))) + 2


def empty(g: Graph, n_origins: int) -> State:
    n, W = len(g.tf), window(g)
    z, one = jnp.zeros((W, n), jnp.float32), jnp.zeros(n, jnp.float32)
    return State(z, z, jnp.zeros(n_origins, jnp.float32), one, one, one + NONE, one)


def _back(h, delay, rows):
    """History ``h`` (window x links; last row = now) at now + 1 - delay."""
    x = h.shape[0] - delay
    lo = jnp.floor(x).astype(jnp.int32)
    f = x - lo
    hi = jnp.minimum(lo + 1, h.shape[0] - 1)
    return h[lo, rows] * (1 - f) + h[hi, rows] * f


def merge_flows(send, recv, g: Graph, n: int):
    """Per movement, the flow into the only link leaving a junction, as UNsim
    merges: every feeder gets an equal share; what some leave unused goes to
    the others in link order, not equally (the overnight log, finding 2)."""
    want = send[g.mi]
    feeders = jax.ops.segment_sum(jnp.ones_like(want), g.mj, n)
    base = jnp.minimum(want, (recv / jnp.maximum(feeders, 1.0))[g.mj])
    rest = recv - jax.ops.segment_sum(base, g.mj, n)
    more = (want - base)[g.order]
    before = jnp.cumsum(more) - more
    before = before - jax.ops.segment_min(before, g.mj[g.order], n)[g.mj[g.order]]
    extra = jnp.clip(rest[g.mj[g.order]] - before, 0.0, more)
    return base.at[g.order].add(extra)


def node_flows(send, recv, beta, g: Graph, n: int):
    """Outflow per link: equal shares of a scarce link, FIFO on each feeder.

    ``level[j]`` is the most any feeder may send in total while feeding j.
    Each round raises it to what fills j given the feeders' other limits."""
    lam = jnp.full(n, 1e9, jnp.float32)  # per receiving link
    used = beta > EPS

    def limited(lam):
        lim = jnp.where(used, lam[g.mj], 1e9)
        return jnp.minimum(send, jax.ops.segment_min(lim, g.mi, n))

    want = send[g.mi] * beta
    over = jax.ops.segment_sum(want, g.mj, n) > recv
    for _ in range(ROUNDS):
        out = limited(lam)
        # feeders at the level of j (or free to rise to it) share what the others leave
        o = out[g.mi]
        top = jnp.where(used & over[g.mj], o, 0.0)
        cur = lam[g.mj]
        at = used & (o >= jnp.minimum(cur, jax.ops.segment_max(top, g.mj, n)[g.mj]) - EPS)
        rest = jax.ops.segment_sum(jnp.where(at, 0.0, o * beta), g.mj, n)
        weight = jax.ops.segment_sum(jnp.where(at, beta, 0.0), g.mj, n)
        lam = jnp.where(over, jnp.maximum(recv - rest, 0.0) / jnp.maximum(weight, EPS), lam)
    out = limited(lam)
    # whatever the rounds left unsolved, nobody receives more than it can take
    into = jax.ops.segment_sum(out[g.mi] * beta, g.mj, n)
    scale = jnp.where(into > recv, recv / jnp.maximum(into, EPS), 1.0)
    out = out * jnp.minimum(1.0, jax.ops.segment_min(jnp.where(used, scale[g.mj], 1.0), g.mi, n))
    merged = jax.ops.segment_sum(jnp.where(g.lone, merge_flows(send, recv, g, n), 0.0), g.mi, n)
    return jnp.where(jax.ops.segment_max(g.lone.astype(jnp.int32), g.mi, n) > 0, merged, out)


def step(s: State, g: Graph, beta, arrive, cap_out, cap_in, cap_acc):
    """One step. ``beta`` (movements,), ``arrive`` (origins,) new vehicles at
    the entries, ``cap_*`` (links,) vehicles per step: at the exit, at the
    entrance, and the capacity a discharging queue is measured against."""
    n = len(g.tf)
    rows = jnp.arange(n)
    up, dn = s.up[-1], s.dn[-1]
    free = jnp.maximum(_back(s.up, g.tf, rows) - dn, 0.0)
    slow = (1 - DROP) * cap_acc
    send = jnp.minimum(free, jnp.where((s.held > 0.5) & (free > slow), jnp.minimum(slow, cap_out), cap_out))
    old = s.age < NONE / 2

    def limit(ahead):
        """Most vehicles that can have entered by now + ahead, behind a queue:
        the congested branch from the exit and, until the queue is old enough
        for that, the coasting state from where it formed."""
        far = s.age + ahead >= g.tw
        return jnp.where(far, _back(s.dn, g.tw + 1 - ahead, rows) + g.store, s.mark + g.qs * (s.age + ahead) + g.coast)

    room = limit(1.0) - up
    felt = old & (s.age + 1 >= g.ts)
    recv = jnp.minimum(jnp.where(felt, jnp.maximum(room, 0.0), 1e9), cap_in)
    # the drop sets in within the step: solve, slow what is held or refused, solve again
    short = lambda out, send: (out < send * (1 - 1e-4) - 1e-5) & ~g.exit  # noqa: E731
    first = node_flows(send, recv, beta, g, n)
    want = jax.ops.segment_sum(send[g.mi] * beta, g.mj, n)
    full = want > recv * (1 + 1e-4) + 1e-5
    held = short(first, send)
    # ... from the moment the queue's tail arrives, a share of the step
    gap, closing = limit(0.0) - up, want - (limit(1.0) - limit(0.0))
    when = jnp.maximum(jnp.where(gap <= 0, 0.0, gap / jnp.maximum(closing, 1e-9)), g.ts - s.age)
    when = jnp.where(felt & (when <= 1.0) & (want <= cap_in), when, 0.0)
    since = jnp.minimum(jax.ops.segment_min(jnp.where(full[g.mj], when[g.mj], 1e9), g.mi, n), 1e9)
    since = jnp.where(since <= 1.0, since, 0.0)
    recv = jnp.where(full, jnp.minimum(recv, when * want + (1 - when) * (1 - DROP) * cap_in), recv)
    sent = send
    send = jnp.where(held, jnp.minimum(send, since * send + (1 - since) * slow), send)
    out = jnp.where(g.exit, send, node_flows(send, recv, beta, g, n))
    held = held | short(out, send)
    moved = out[g.mi] * beta
    into = jax.ops.segment_sum(moved, g.mj, n)
    waiting = s.queue + arrive
    enter = jnp.where(g.origin >= 0, jnp.minimum(waiting[g.origin], recv), 0.0)
    queue = waiting - jax.ops.segment_sum(enter, jnp.where(g.origin >= 0, g.origin, len(waiting)), len(waiting) + 1)[:-1]
    new_up, new_dn = up + into + enter, dn + out
    # a queue forms where a link is held, by a junction or its own exit; it
    # ends once what could leave no longer exceeds the discharge rate
    stop = held | ((cap_out < g.cap * (1 - 1e-4)) & (free > cap_out) & ~g.exit)
    age = jnp.where(stop | (old & (free > slow)), jnp.where(old, s.age + 1, 1.0 - jnp.where(held, since, 0.0)), NONE)
    mark = jnp.where(old, s.mark, dn + jnp.where(held, jnp.minimum(since * sent, out), 0.0))
    held = (held | ((s.held > 0.5) & (free > slow))).astype(jnp.float32)
    full = full.astype(jnp.float32)
    return State(jnp.concatenate([s.up[1:], new_up[None]]), jnp.concatenate([s.dn[1:], new_dn[None]]), queue, held, full, age, mark), moved


def capacities(g: Graph, gate, open_, shut):
    """Per link and period, from lever settings (:class:`ripple_lab.rollout.Setting`)."""
    c = g.cap[:, None]
    acc = c * open_
    return acc * 1.0 if gate is None else jnp.minimum(acc, c * gate), jnp.where(shut > 0.5, 0.0, acc), acc


def run(s: State, g: Graph, betas, arrivals, caps, steps_per_period: int, every: int):
    """Roll out with given shares. ``betas`` (periods, movements),
    ``arrivals`` (steps, origins), ``caps`` three (links, periods) arrays.
    Returns (state, vehicles on links (records, links), waiting (records,
    origins), cumulative left (records, links)), a record every ``every`` steps."""
    cap_out, cap_in, cap_acc = caps

    def one(s, k):
        p = k // steps_per_period
        s, _ = step(s, g, betas[p], arrivals[k], cap_out[:, p], cap_in[:, p], cap_acc[:, p])
        return s, None

    def record(s, r):
        s, _ = jax.lax.scan(one, s, r * every + jnp.arange(every))
        return s, (s.up[-1] - s.dn[-1], s.queue, s.dn[-1])

    return jax.lax.scan(record, s, jnp.arange(arrivals.shape[0] // every))
