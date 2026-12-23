"""Train the learned part of the world model (docs/e3-world-model.md).

    python -m experiments.train_world --seed 0 --minutes 45

Each sample: a truth run and a start minute. The model is brought there with
the true splits (no gradient), then predicts 10 minutes on its own; the loss
is the error in vehicles per link and minute, relative to the vehicles there,
plus the relative error in time spent. Congested runs are drawn more often,
because elsewhere the model without learning is already right."""

from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")

import jax
import jax.numpy as jnp
import numpy as np
import optax

from ripple_lab import closure
from ripple_lab import world_core as wc
from ripple_lab import world_data as data
from ripple_lab import world_model as wm

AHEAD = 10  # minutes predicted with gradient
STARTS = (5, 10, 15, 20, 25, 30, 35, 40, 45)


def forced(g, r, arrivals, setting, shares, w, minutes):
    """The model after ``minutes`` (traced) driven by the true splits."""
    caps = wc.capacities(g, *setting[:3])

    def minute(t, c):
        w, goes = c
        p = t // 5
        seen = wm.crossing_s(w.core.up[-1] - w.core.dn[-1], g, r)
        goes = jax.lax.cond(t % 5 == 0, lambda _: wm.onward(seen + setting[3][:, p] + wm.AVOID_S * setting[2][:, p], g, r)[0],
                            lambda _: goes, None)

        def one(c, k):
            s, m = wc.step(c[0], g, shares[t], arrivals[k], caps[0][:, p], caps[1][:, p], caps[2][:, p])
            return (s, c[1] + m), None

        up = w.core.up[-1]
        (core, moved), _ = jax.lax.scan(one, (w.core, jnp.zeros(len(g.mi), jnp.float32)), t * 12 + jnp.arange(12))
        return wm.carry_mix(w, core, jnp.where(g.origin >= 0, core.up[-1] - up, 0.0), moved, goes, g, r, 2), goes

    return jax.lax.fori_loop(0, minutes, minute, (w, jnp.zeros((len(g.mi), r.ends_at.shape[1]), jnp.float32)))[0]


def sample_loss(params, g, r, arrivals, setting, shares, on, spent, w, s0):
    setting = tuple(jnp.asarray(x) for x in setting)
    w = jax.lax.stop_gradient(forced(g, r, arrivals, setting, shares, w, s0))
    a = jax.lax.dynamic_slice_in_dim(arrivals, s0 * 12, AHEAD * 12)
    # shift the settings so that the rollout's period 0 is the start period
    pad = lambda x: jax.lax.dynamic_slice_in_dim(x, s0 // 5, AHEAD // 5, axis=1)  # noqa: E731
    _, pred, _, sp, _ = wm.rollout(g, r, a, tuple(pad(x) for x in setting), closure.correct(params), sweeps=2, w=w)
    true = jax.lax.dynamic_slice_in_dim(on, s0, AHEAD)
    e_on = jnp.sum(jnp.abs(pred - true)) / jnp.maximum(jnp.sum(true), 20.0)
    Jt = spent[s0 + AHEAD] - spent[s0]
    e_j = jnp.abs(jnp.sum(sp) - Jt) / jnp.maximum(Jt, 1.0)
    return e_on + e_j, (e_on, e_j)


def batch_loss(params, g, r, w, *xs):
    loss, aux = jax.vmap(lambda *x: sample_loss(params, g, r, *x[:-1], w, x[-1]))(*xs)
    return jnp.mean(loss), aux


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--minutes", type=float, default=45)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--hidden", type=int, default=closure.HIDDEN)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--sets", default="train,grids")
    p.add_argument("--out", default="data/world_models")
    a = p.parse_args()
    jax.config.update("jax_compilation_cache_dir", "data/jax_cache")
    rng = np.random.default_rng(1000 + a.seed)
    truths = []
    for folder in a.sets.split(","):
        for name in data.names(folder):
            t = data.load(folder, name)
            truths.append((data.pad(t, data.SIZES[data.size_of(t)]), data.size_of(t)))
    # congestion of each run: time spent over the least of its network per vehicle
    prob = []
    for t, _ in truths:
        per = t.tts[:, -1] / t.arrivals.sum((1, 2))
        x = per / per.min()
        prob.append(np.clip(x - 1, 0.02, 2.0))
    order = np.array([x.sum() / len(x) + 0.05 for x in prob])
    order = order / order.sum()
    params = closure.init(a.seed, a.hidden)
    steps_guess = max(200, int(a.minutes * 60 / 1.0))
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(optax.cosine_decay_schedule(a.lr, steps_guess, 0.05)))
    state = opt.init(params)
    grad = jax.jit(jax.value_and_grad(batch_loss, has_aux=True))

    @jax.jit
    def update(params, state, g):
        up, state = opt.update(g, state)
        return optax.apply_updates(params, up), state

    shares = {}
    t0, k, seen, skipped = time.time(), 0, [], 0
    while time.time() - t0 < a.minutes * 60:
        i = int(rng.choice(len(truths), p=order))
        t, size = truths[i]
        rows = rng.choice(len(prob[i]), a.batch, p=prob[i] / prob[i].sum())
        if i not in shares:
            shares[i] = data.true_shares(t)
        n, _, D, O = data.SIZES[size]
        s0 = rng.choice(STARTS, a.batch).astype(np.int32)
        (loss, aux), g = grad(params, t.g, t.r, data.start(n, D, O), t.arrivals[rows], tuple(x[rows] for x in t.setting),
                              shares[i][rows], t.on[rows], t.tts[rows].astype(np.float32), s0)
        if np.isfinite(float(loss)) and all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree.leaves(g)):
            params, state = update(params, state, g)
        else:
            skipped += 1
        seen.append([float(loss), float(aux[0].mean()), float(aux[1].mean())])
        k += 1
        if k % 50 == 0:
            m = np.mean(seen[-50:], axis=0)
            print(f"seed {a.seed} step {k} {time.time() - t0:.0f}s loss {m[0]:.4f} links {m[1]:.4f} J {m[2]:.4f} skipped {skipped}", flush=True)
            os.makedirs(a.out, exist_ok=True)
            closure.save(f"{a.out}/seed{a.seed}.npz", [params])
    json.dump({"args": vars(a), "steps": k, "loss": seen}, open(f"{a.out}/seed{a.seed}.json", "w"))
    closure.save(f"{a.out}/seed{a.seed}.npz", [params])


if __name__ == "__main__":
    main()
