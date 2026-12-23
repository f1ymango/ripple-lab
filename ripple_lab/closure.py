"""The learned part of the world model: a small graph network that corrects
junction splits and link capacities (docs/e3-world-model.md).

Every input is dimensionless and local, and the weights are shared by all
links and movements, so one set of weights serves any network. Outputs:

* per movement, a factor exp(d), |d| <= 1.5, on its share (renormalised);
* per link, factors within +-15% on what it can send and take in.

The output layer starts at zero, so an untrained correction changes nothing
(:func:`init`). Plain JAX: two rounds of message passing are a few lines."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from . import world_model as wm

LINK_F, MOVE_F, HIDDEN, ROUNDS = 16, 5, 32, 2
SHIFT, STRETCH = 1.5, 0.15


def init(seed: int, hidden: int = HIDDEN) -> dict:
    rng = np.random.default_rng(seed)
    lin = lambda a, b, s=1.0: {"w": jnp.asarray(rng.normal(0, s / np.sqrt(a), (a, b)), jnp.float32),  # noqa: E731
                               "b": jnp.zeros(b, jnp.float32)}
    H = hidden
    return {"enc": lin(LINK_F, H), "enc2": lin(H, H),
            "rounds": [{"down": lin(H, H), "up": lin(H, H), "mix": lin(3 * H, H)} for _ in range(ROUNDS)],
            "move": lin(2 * H + MOVE_F, H), "move_out": lin(H, 1, 0.0), "link_out": lin(H, 2, 0.0)}


def _f(p, x):
    return x @ p["w"] + p["b"]


def features(w: wm.World, cost, seen, beta, p, caps, g, r):
    core = w.core
    on = core.up[-1] - core.dn[-1]
    back = min(12, core.up.shape[0] - 1)  # the last minute, or the window if shorter
    q = jnp.maximum(g.cap, 1e-6)
    inflow = (core.up[-1] - core.up[-1 - back]) / (back * q)
    outflow = (core.dn[-1] - core.dn[-1 - back]) / (back * q)
    waiting = jnp.where(g.origin >= 0, core.queue[g.origin], 0.0)
    delay = seen / r.free_s
    link = jnp.stack([
        on / jnp.maximum(g.store, 1e-6), jnp.minimum(on / jnp.maximum(r.kc, 1e-6), 5.0) / 5.0, (on > r.kc).astype(jnp.float32),
        inflow, outflow, core.held, core.full, jnp.log1p(waiting / jnp.maximum(g.store, 1e-6)),
        jnp.log1p(jnp.minimum(delay, 100.0) - 1.0), caps[0][:, p] / q, caps[1][:, p] / q, jnp.log(g.tf) / 3.0,
        jnp.log(g.tw) / 3.0, g.exit.astype(jnp.float32), (g.origin >= 0).astype(jnp.float32),
        jnp.log1p(jnp.maximum(cost - seen, 0.0) / r.free_s) / 5.0], axis=1)
    took = beta * outflow[g.mi]
    move = jnp.stack([beta, took, on[g.mj] / jnp.maximum(g.store[g.mj], 1e-6),
                      jnp.minimum(q[g.mj] / q[g.mi], 4.0) / 4.0, core.full[g.mj]], axis=1)
    return link, move


def correct(params):
    """A ``correct`` argument for :func:`world_model.rollout`."""

    def f(w, V, cost, seen, beta, p, caps, g, r):
        n = len(g.tf)
        x, e = features(w, cost, seen, beta, p, caps, g, r)
        h = jax.nn.gelu(_f(params["enc2"], jax.nn.gelu(_f(params["enc"], x))))
        one = jnp.ones(len(g.mi), jnp.float32)
        din = jnp.maximum(jax.ops.segment_sum(one, g.mj, n), 1.0)[:, None]
        dout = jnp.maximum(jax.ops.segment_sum(one, g.mi, n), 1.0)[:, None]
        for q in params["rounds"]:
            down = jax.ops.segment_sum(_f(q["down"], h)[g.mi], g.mj, n) / din
            up = jax.ops.segment_sum(_f(q["up"], h)[g.mj], g.mi, n) / dout
            h = h + jax.nn.gelu(_f(q["mix"], jnp.concatenate([h, down, up], axis=1)))
        m = jax.nn.gelu(_f(params["move"], jnp.concatenate([h[g.mi], h[g.mj], e], axis=1)))
        lean = jnp.exp(SHIFT * jnp.tanh(_f(params["move_out"], m)[:, 0]))
        z = jnp.exp(STRETCH * jnp.tanh(_f(params["link_out"], h)))
        return lean, z[:, 0], z[:, 1]

    return f


def save(path, params_list):
    flat = {}
    for k, p in enumerate(params_list):
        leaves = jax.tree_util.tree_flatten_with_path(p)[0]
        flat.update({f"{k}|" + jax.tree_util.keystr(a): np.asarray(v) for a, v in leaves})
    np.savez(path, **flat)


def load(path) -> list[dict]:
    z = np.load(path)
    count = 1 + max(int(k.split("|")[0]) for k in z.files)
    out = []
    for k in range(count):
        ref = init(0, z[f"{k}|['enc']['w']"].shape[1])
        paths, tree = jax.tree_util.tree_flatten_with_path(ref)
        out.append(jax.tree_util.tree_unflatten(tree, [jnp.asarray(z[f"{k}|" + jax.tree_util.keystr(a)]) for a, _ in paths]))
    return out
