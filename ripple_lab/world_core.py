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
  rate (1 - drop) x capacity while the link was held in the last step and
  still has a queue;
* receive = min(N_dn(t + 1 - tw) + storage - N_up(t), capacity), at the
  merging rate while the link refused vehicles in the last step;
* node model: first in, first out per link; where a link cannot take all that
  is directed at it, the links feeding it share it equally up to their
  demand (UNsim's equal merge priorities), found by a few fixed-point rounds.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

DROP = 0.1
ROUNDS = 3  # fixed-point rounds of the node model
EPS = 1e-6


class Graph(NamedTuple):
    """Static arrays of one network, or of several laid side by side."""

    tf: Any  # (links,) free-flow delay, steps (>= 1)
    tw: Any  # (links,) backward-wave delay, steps
    cap: Any  # (links,) vehicles per step at capacity
    store: Any  # (links,) vehicles at jam density
    origin: Any  # (links,) index of the origin feeding the link, -1 if none
    exit: Any  # (links,) bool: vehicles leaving it leave the network
    mi: Any  # (movements,) from link
    mj: Any  # (movements,) to link


def graph(sc: dict, moves_in, moves_out, dt_s: float = 5.0) -> Graph:
    L = sc["link"]
    f = lambda k: np.array([float(l[k]) for l in L])  # noqa: E731
    u, q, kj, km, lanes = f("free_speed"), f("capacity"), f("rpl_jam_density"), f("length"), f("lanes")
    w = q / (kj - q / u)
    tails = {l["from_node_id"] for l in L}
    heads = {l["to_node_id"] for l in L}
    origins = list(dict.fromkeys(r["origin_node_id"] for r in sc["demand"]))
    f32 = lambda x: np.asarray(x, np.float32)  # noqa: E731
    return Graph(f32(np.maximum(km / u * 3600 / dt_s, 1.0)), f32(np.maximum(km / w * 3600 / dt_s, 1.0)),
                 f32(lanes * q * dt_s / 3600), f32(lanes * kj * km),
                 np.array([origins.index(l["from_node_id"]) if l["from_node_id"] in origins else -1 for l in L], np.int32),
                 np.array([l["to_node_id"] not in tails for l in L]),
                 np.asarray(moves_in, np.int32), np.asarray(moves_out, np.int32))


class State(NamedTuple):
    up: Any  # (window, links) cumulative vehicles entered, last row now
    dn: Any  # (window, links) cumulative vehicles left
    queue: Any  # (origins,) waiting to enter
    held: Any  # (links,) 1 if the link could not send all it wanted last step
    full: Any  # (links,) 1 if the link refused vehicles last step


def window(g: Graph) -> int:
    return int(np.ceil(max(np.max(g.tf), np.max(g.tw)))) + 2


def empty(g: Graph, n_origins: int) -> State:
    n, W = len(g.tf), window(g)
    z = jnp.zeros((W, n), jnp.float32)
    return State(z, z, jnp.zeros(n_origins, jnp.float32), jnp.zeros(n, jnp.float32), jnp.zeros(n, jnp.float32))


def _back(h, delay, rows):
    """History ``h`` (window x links; last row = now) at now + 1 - delay."""
    x = h.shape[0] - delay
    lo = jnp.floor(x).astype(jnp.int32)
    f = x - lo
    hi = jnp.minimum(lo + 1, h.shape[0] - 1)
    return h[lo, rows] * (1 - f) + h[hi, rows] * f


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
    return out * jnp.minimum(1.0, jax.ops.segment_min(jnp.where(used, scale[g.mj], 1.0), g.mi, n))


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
    recv = jnp.maximum(_back(s.dn, g.tw, rows) + g.store - up, 0.0)
    recv = jnp.minimum(recv, jnp.where(s.full > 0.5, (1 - DROP) * cap_in, cap_in))
    out = jnp.where(g.exit, send, node_flows(send, recv, beta, g, n))
    moved = out[g.mi] * beta
    into = jax.ops.segment_sum(moved, g.mj, n)
    waiting = s.queue + arrive
    enter = jnp.where(g.origin >= 0, jnp.minimum(waiting[g.origin], recv), 0.0)
    queue = waiting - jax.ops.segment_sum(enter, jnp.where(g.origin >= 0, g.origin, len(waiting)), len(waiting) + 1)[:-1]
    held = (out < send * (1 - 1e-4) - 1e-5).astype(jnp.float32)
    full = (jax.ops.segment_sum(send[g.mi] * beta, g.mj, n) > recv * (1 + 1e-4) + 1e-5).astype(jnp.float32)
    new_up, new_dn = up + into + enter, dn + out
    return State(jnp.concatenate([s.up[1:], new_up[None]]), jnp.concatenate([s.dn[1:], new_dn[None]]), queue, held, full), moved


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
