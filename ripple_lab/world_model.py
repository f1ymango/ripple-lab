"""The world model: the conservation core (:mod:`ripple_lab.world_core`) with
route response and a learned correction (docs/e3-world-model.md).

Once per route-update period (5 min) it finds, for every destination, the
fastest way on from each link under the times drivers currently see (plus
advice, plus a penalty on shut links). Every minute it splits each link's
outflow by the destinations of the vehicles next in line on it:

    share[i -> j] = sum over destinations d of mix[i, d] x goes[i -> j, d]

and the learned part (:mod:`ripple_lab.closure`) corrects these shares."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import world_core as wc

AVOID_S = 3600.0
MINUTE = 60.0


class Routes(NamedTuple):
    """What route choice needs beyond :class:`world_core.Graph`."""

    free_s: Any  # (links,) free-flow crossing time, s
    kc: Any  # (links,) vehicles on the link at critical density
    wave: Any  # (links,) backward-wave crossing time, s
    ends_at: Any  # (links, destinations) 1 where the link leads to the destination
    od: Any  # (origins, destinations) share of each origin's demand


def routes(sc: dict) -> Routes:
    L = sc["link"]
    f = lambda k: np.array([float(l[k]) for l in L])  # noqa: E731
    u, q, kj, km, lanes = f("free_speed"), f("capacity"), f("rpl_jam_density"), f("length"), f("lanes")
    w = q / (kj - q / u)
    dests = list(dict.fromkeys(r["destination_node_id"] for r in sc["demand"]))
    origins = list(dict.fromkeys(r["origin_node_id"] for r in sc["demand"]))
    od = np.zeros((len(origins), len(dests)))
    for r in sc["demand"]:
        od[origins.index(r["origin_node_id"]), dests.index(r["destination_node_id"])] += max(r["profile"]["veh_h"])
    ends = np.array([[l["to_node_id"] == d for d in dests] for l in L])
    f32 = lambda x: np.asarray(x, np.float32)  # noqa: E731
    return Routes(f32(km / u * 3600), f32(q / u * lanes * km), f32(km / w * 3600), f32(ends),
                  f32(od / od.sum(1, keepdims=True)))


def crossing_s(on, g: wc.Graph, r: Routes):
    """Time drivers see on each link: UNsim's average-density speed."""
    k = jnp.maximum(on, 1e-6)
    slow = r.wave * k / jnp.maximum(g.store - k, 1e-3 * g.store)  # L / v on the congested branch
    return jnp.where(on <= r.kc, r.free_s, jnp.maximum(slow, r.free_s))


def onward(cost, g: wc.Graph, r: Routes, hops: int = 80):
    """goes[movement, destination]: 1 where the movement is the fastest way on."""
    n = len(cost)
    big = 1e9
    here = jnp.where(r.ends_at > 0.5, 0.0, big)

    def sweep(V):
        best = jax.ops.segment_min(V[g.mj], g.mi, n)
        return jnp.minimum(cost[:, None] + jnp.minimum(best, here), big)

    def more(c):
        V, W, k = c
        return (k < hops) & jnp.any(V != W)

    V0 = jnp.full((n, r.ends_at.shape[1]), big, jnp.float32)
    V, _, _ = jax.lax.while_loop(more, lambda c: (sweep(c[0]), c[0], c[2] + 1), (sweep(V0), V0, 0))
    ahead = V[g.mj]
    best = jax.ops.segment_min(ahead, g.mi, n)[g.mi]
    first = jax.ops.segment_min(jnp.where(ahead <= best, jnp.arange(len(g.mi))[:, None], len(g.mi)), g.mi, n)[g.mi]
    return ((jnp.arange(len(g.mi))[:, None] == first) & (best < big / 2)).astype(jnp.float32), V


class World(NamedTuple):
    core: wc.State
    mix: Any  # (links, destinations) composition of the vehicles leaving each link
    seen: Any  # (MEMORY, links) cumulative vehicles entered at the last minute ends, newest last
    by: Any  # (MEMORY, links, destinations) the same by destination


MEMORY = 24  # minutes of entries remembered; older vehicles count as the oldest


def start(g: wc.Graph, r: Routes) -> World:
    n, D = r.ends_at.shape
    z = jnp.zeros((MEMORY, n), jnp.float32)
    return World(wc.empty(g, r.od.shape[0]), jnp.full((n, D), 1.0 / D, jnp.float32), z, jnp.zeros((MEMORY, n, D), jnp.float32))


def split(mix, goes, g: wc.Graph):
    """Movement shares from destinations, summing to one per link."""
    n = mix.shape[0]
    b = jnp.sum(mix[g.mi] * goes, axis=1)
    tot = jax.ops.segment_sum(b, g.mi, n)[g.mi]
    k = jax.ops.segment_sum(jnp.ones_like(b), g.mi, n)[g.mi]
    return jnp.where(tot > 1e-6, b / jnp.maximum(tot, 1e-6), 1.0 / k)


def _entered_by(seen, by, count):
    """Vehicles by destination among the first ``count`` to enter each link:
    linear between minute ends (first in, first out)."""
    n = count.shape[0]
    k = jnp.clip(jnp.sum(seen < count[None], axis=0), 1, seen.shape[0] - 1)
    rows = jnp.arange(n)
    a, b = seen[k - 1, rows], seen[k, rows]
    f = jnp.clip((count - a) / jnp.maximum(b - a, 1e-6), 0.0, 1.0)[:, None]
    return by[k - 1, rows] * (1 - f) + by[k, rows] * f


def carry_mix(w: World, core, entered, moved, goes, g: wc.Graph, r: Routes, sweeps: int):
    """Destinations after a minute, first in, first out on every link.
    Vehicles may cross several links within the minute, so the entries of the
    minute and the exits they feed are found together in a few sweeps."""
    n = w.mix.shape[0]
    fresh = jnp.where(g.origin[:, None] >= 0, r.od[g.origin] * entered[:, None], 0.0)
    before = _entered_by(w.seen, w.by, w.core.dn[-1])
    seen = jnp.concatenate([w.seen[1:], core.up[-1][None]])
    mix = w.mix
    for _ in range(sweeps):
        part = mix[g.mi] * goes
        part = part * (moved / jnp.maximum(jnp.sum(part, axis=1), 1e-9))[:, None]
        by = jnp.concatenate([w.by[1:], (w.by[-1] + fresh + jax.ops.segment_sum(part, g.mj, n))[None]])
        left = jnp.maximum(_entered_by(seen, by, core.dn[-1]) - before, 0.0)
        size = jnp.sum(left, axis=1, keepdims=True)
        mix = jnp.where(size > 1e-3, left / jnp.maximum(size, 1e-3), w.mix)
    # the minute to come: the vehicles next in line, as many as left in this one
    ahead = jnp.minimum(core.dn[-1] + jnp.maximum(core.dn[-1] - w.core.dn[-1], 1.0), core.up[-1])
    nxt = jnp.maximum(_entered_by(seen, by, ahead) - _entered_by(seen, by, core.dn[-1]), 0.0)
    size = jnp.sum(nxt, axis=1, keepdims=True)
    return World(core, jnp.where(size > 0.05, nxt / jnp.maximum(size, 0.05), mix), seen, by)


def rollout(g: wc.Graph, r: Routes, arrivals, setting, correct=None, sweeps: int = 5, steps_per_min: int = 12,
            w: World | None = None, period0: int = 0):
    """Predict every minute. ``arrivals`` (steps, origins); ``setting`` =
    (gate, open_, shut, advice), each (links, periods). ``correct(features)``
    -> movement logit corrections, or None for no learning.

    Returns (world, vehicles on links (minutes, links), waiting (minutes,
    origins), vehicle-hours per minute, shares (minutes, movements))."""
    gate, open_, shut, advice = setting
    caps = wc.capacities(g, gate, open_, shut)
    n = len(g.tf)
    w = start(g, r) if w is None else w
    h = 5.0 / 3600

    def minute(c, t):
        w, goes, V, cost = c
        p = period0 + t // 5
        on = w.core.up[-1] - w.core.dn[-1]
        seen = crossing_s(on, g, r)

        def replan(_):
            cost = seen + advice[:, p] + AVOID_S * shut[:, p]
            goes, V = onward(jax.lax.stop_gradient(cost), g, r)
            return goes, V, cost

        goes, V, cost = jax.lax.cond(t % 5 == 0, replan, lambda _: (goes, V, cost), None)
        beta = split(w.mix, goes, g)
        if correct is not None:
            beta = correct(w, goes, V, cost, seen, beta, p, caps, g, r)

        def one(c, k):
            s, moved, spent = c
            spent = spent + (jnp.sum(s.up[-1] - s.dn[-1]) + jnp.sum(s.queue)) * h
            s, m = wc.step(s, g, beta, arrivals[k], caps[0][:, p], caps[1][:, p], caps[2][:, p])
            return (s, moved + m, spent), None

        up0 = w.core.up[-1]
        (core, moved, spent), _ = jax.lax.scan(one, (w.core, jnp.zeros_like(beta), 0.0), t * steps_per_min + jnp.arange(steps_per_min))
        entered = jnp.where(g.origin >= 0, core.up[-1] - up0, 0.0)
        w = carry_mix(w, core, entered, moved, goes, g, r, sweeps)
        return (w, goes, V, cost), (core.up[-1] - core.dn[-1], core.queue, spent, beta)

    M, D = len(g.mi), r.ends_at.shape[1]
    init = (w, jnp.zeros((M, D), jnp.float32), jnp.zeros((n, D), jnp.float32), jnp.zeros(n, jnp.float32))
    (w, _, _, _), rec = jax.lax.scan(minute, init, jnp.arange(arrivals.shape[0] // steps_per_min))
    return (w,) + rec
