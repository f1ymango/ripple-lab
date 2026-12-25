"""The world model: the conservation core (:mod:`ripple_lab.world_core`) with
route response and a learned correction (docs/e3-world-model.md).

Once per route-update period (5 min) it finds, for every destination, the
fastest way on from each link under the times drivers currently see (plus
advice, plus a penalty on shut links). Every minute it splits each link's
outflow by the destinations of the vehicles on it, a well-mixed tank:

    share[i -> j] = sum over destinations d of mix[i, d] x goes[i -> j, d]

and the learned part (:mod:`ripple_lab.closure`), evaluated once per period,
corrects these shares and the links' capacities."""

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
    load: Any  # (links, destinations) vehicles on each link by destination


def start(g: wc.Graph, r: Routes) -> World:
    n, D = r.ends_at.shape
    return World(wc.empty(g, r.od.shape[0]), jnp.zeros((n, D), jnp.float32), jnp.zeros((n, D), jnp.float32))


PERIOD = 5  # minutes between route updates
# engine steps between refreshes of the splits, within a period: often right
# after a route update, when each link's mix of destinations changes fastest
BLOCKS = (2,) * 6 + (4,) * 3 + (6, 6, 12, 12)


def split(mix, goes, g: wc.Graph):
    """Movement shares from destinations, summing to one per link."""
    n = mix.shape[0]
    b = jnp.sum(mix[g.mi] * goes, axis=1)
    tot = jax.ops.segment_sum(b, g.mi, n)[g.mi]
    k = jax.ops.segment_sum(jnp.ones_like(b), g.mi, n)[g.mi]
    return jnp.where(tot > 1e-6, b / jnp.maximum(tot, 1e-6), 1.0 / k)


def carry_mix(w: World, core, entered, moved, goes, g: wc.Graph, r: Routes, sweeps: int) -> World:
    """Destinations after a block of steps. Each link is a mixed tank: the vehicles
    that leave have the composition of all that were on it or entered.
    Vehicles may cross several links within a long block, so inflows and the
    tanks they come from are found together in ``sweeps`` rounds. (Tracking first
    in, first out predicted slightly better at several times the cost: the
    overnight log, decision 7.)"""
    n = w.mix.shape[0]
    fresh = jnp.where(g.origin[:, None] >= 0, r.od[g.origin] * entered[:, None], 0.0)
    mix = w.mix
    for _ in range(sweeps):
        part = mix[g.mi] * goes
        part = part * (moved / jnp.maximum(jnp.sum(part, axis=1), 1e-9))[:, None]
        total = w.load + fresh + jax.ops.segment_sum(part, g.mj, n)
        size = jnp.sum(total, axis=1, keepdims=True)
        mix = jnp.where(size > 1e-4, total / jnp.maximum(size, 1e-4), w.mix)
    return World(core, mix, mix * (core.up[-1] - core.dn[-1])[:, None])


def rollout(g: wc.Graph, r: Routes, arrivals, setting, correct=None, sweeps: int = 1, w: World | None = None,
            period0: int = 0, blocks: tuple = BLOCKS):
    """Predict every minute. ``arrivals`` (steps, origins), whole periods;
    ``setting`` = (gate, open_, shut, advice), each (links, periods).
    ``correct``: the learned part (:func:`ripple_lab.closure.correct`), or
    None for none. ``w``, ``period0``: start from this state in this period;
    ``arrivals`` then start there too.

    Returns (world, vehicles on links (minutes, links), waiting (minutes,
    origins), vehicle-hours per minute, shares (minutes, movements),
    cumulative vehicles that left each link (minutes, links))."""
    gate, open_, shut, advice = (jnp.asarray(x) for x in setting)
    caps = wc.capacities(g, gate, open_, shut)
    n = len(g.tf)
    w = start(g, r) if w is None else w
    h = 5.0 / 3600

    def period(w, q):
        p = period0 + q
        seen = crossing_s(w.core.up[-1] - w.core.dn[-1], g, r)
        cost = seen + advice[:, p] + AVOID_S * shut[:, p]
        goes, _ = onward(jax.lax.stop_gradient(cost), g, r)
        c_out, c_in, c_acc = (c[:, p] for c in caps)
        if correct is not None:
            lean, sends, takes = correct(w, cost, seen, split(w.mix, goes, g), p, caps, g, r)
            c_out, c_in, c_acc = c_out * sends, c_in * takes, c_acc * sends
        k, hours, rows = q * 60, 0.0, []
        for size in blocks:
            beta = split(w.mix, goes, g)
            if correct is not None:
                b = beta * lean
                tot = jax.ops.segment_sum(b, g.mi, n)[g.mi]
                beta = jnp.where(tot > 1e-6, b / jnp.maximum(tot, 1e-6), beta)

            def one(c, k):
                s, moved, spent = c
                spent = spent + (jnp.sum(s.up[-1] - s.dn[-1]) + jnp.sum(s.queue)) * h
                s, m = wc.step(s, g, beta, arrivals[k], c_out, c_in, c_acc)
                return (s, moved + m, spent), None

            up0 = w.core.up[-1]
            (core, moved, hours), _ = jax.lax.scan(one, (w.core, jnp.zeros_like(beta), hours), k + jnp.arange(size))
            entered = jnp.where(g.origin >= 0, core.up[-1] - up0, 0.0)
            w = carry_mix(w, core, entered, moved, goes, g, r, sweeps)
            k = k + size
            rows.append((core.up[-1] - core.dn[-1], core.queue, hours, beta, core.dn[-1]))
        ends = np.cumsum(blocks)
        at = [int(np.nonzero(ends == 12 * m)[0][0]) for m in range(1, PERIOD + 1)]  # blocks that end a minute
        on, queue, spent, beta, left = (jnp.stack([rows[b][c] for b in at]) for c in range(5))
        return w, (on, queue, jnp.diff(spent, prepend=0.0), beta, left)

    w, rec = jax.lax.scan(period, w, jnp.arange(arrivals.shape[0] // 60))
    return (w,) + tuple(x.reshape((-1,) + x.shape[2:]) for x in rec)
