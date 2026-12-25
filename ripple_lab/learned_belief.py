"""A belief about a city, formed by watching it (docs/understanding-plan.md, step 2).

Two small networks practise in imagined cities, where they learn to foresee *how wrong a belief will turn
out on later days* from what replaying the watched days showed (:mod:`ripple_lab.watching`): one for
the dials of the whole city (share, follow, drop), one for which road goes first at a junction,
and how strongly. The belief held is the one expected to be least wrong. They are never told what a
city hides. The same choices made without a network, by evidence alone, are kept as a rival."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from . import watching as wa
from . import world_core as wc

SCALE = np.log(10.0)


def seen_whole(anchors, watched) -> np.ndarray:
    """What replaying the anchors showed (32, 2): each part against the usual belief's."""
    x = np.log(np.maximum(np.asarray(anchors), 1e-3))
    return np.concatenate([(x[1:] - x[:1]).clip(-3, 3).ravel(), x[0] - [10.0, -1.0], [0.5 * np.log(watched)]])


def asked_whole(beliefs, judged, watched) -> np.ndarray:
    """(beliefs, features): how each did on the watched days, what it is, and how far it is from the best there."""
    B, J = np.asarray(beliefs), np.asarray(judged)
    x = np.stack([np.log(B[:, 0]) / SCALE, B[:, 1], B[:, 2] / 0.3], 1)
    rel = J / np.maximum(J.min(0), 1e-9) - 1
    best = x[np.argmin(wa.score(J))]
    usual = np.stack([B[:, 0] > 0.999, np.abs(B[:, 1] - 1) < 1e-6, np.abs(B[:, 2] - wc.DROP) < 1e-6], 1)
    n = len(B)
    return np.concatenate([(rel * [20, 5]).clip(0, 5), x, x - best, usual, np.broadcast_to(best, (n, 3)), np.full((n, 1), J[:, 1].min() * 3), np.full((n, 1), 0.5 * np.log(watched))], 1)


def seen_corner(past, cap, number, group, watched) -> tuple[np.ndarray, np.ndarray]:
    """For every junction and option (road k first with strength z): what replaying showed,
    beside its rivals and beside the rest of the city. Returns (junctions, options, features) and
    which options exist. ``past`` (1 + options, junctions) from :func:`watching.local`."""
    J, K, Z = past.shape[1], wa.ROADS, len(wa.STRENGTH)
    size, exists = np.zeros((J, K)), np.zeros((J, K), bool)
    at = (number >= 0) & (number < K)
    size[group[at], number[at]], exists[group[at], number[at]] = cap[at], True
    gain = squash(past[1:] - past[:1]).reshape(Z, K, J).transpose(2, 0, 1)  # junctions, strengths, roads
    gain = np.where(exists[:, None], gain, 0.0)
    best = np.where(exists[:, None], gain, 9.0)
    others = np.stack([np.where(np.arange(K) == k, 9.0, best).min((1, 2)) for k in range(K)], 1)
    big = np.log(np.maximum(size, 1e-9) / np.maximum(size.max(1, keepdims=True), 1e-9)).clip(-3, 0)
    ties = (np.abs(big) < 1e-6).sum(1, keepdims=True)
    many = exists.sum(1, keepdims=True)
    weigh = np.abs(gain).max((1, 2))
    contested = (many[:, 0] > 1) & (weigh > 0.3)
    top = np.minimum(best.min(2), 0)[contested]  # contested junctions x strengths
    city = np.concatenate([top.mean(0) if len(top) else np.zeros(Z), [(top.min(1) < -0.5).mean() if len(top) else 0.0, np.log1p(len(top)) / 4]])
    rows = []
    for z in range(Z):
        rows.append(np.concatenate([gain.transpose(0, 2, 1), np.repeat(others[..., None].clip(-9, 3), 1, 2), big[..., None], np.repeat(ties[:, None] / 3, K, 1),
                                    np.repeat(many[:, None] / 3, K, 1), np.repeat(squash(past[0])[:, None, None] / 4, K, 1), np.broadcast_to(np.arange(Z) == z, (J, K, Z)),
                                    np.broadcast_to(city, (J, K, len(city))), np.full((J, K, 1), city[z] - city[:Z].min()), np.full((J, K, 1), 0.5 * np.log(watched))], -1))
    return np.stack(rows, 1), np.repeat((exists & (many > 1))[:, None], Z, 1)


def squash(x):
    return np.sign(x) * np.log1p(np.abs(x) / 3.0)


# ---------------------------------------------------------------- a small network, by hand
def network(sizes, rng):
    return [(rng.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32), np.zeros(b, np.float32)) for a, b in zip(sizes[:-1], sizes[1:])]


def play(net, x, xp=np):
    for k, (w, b) in enumerate(net):
        x = x @ w + b
        if k < len(net) - 1:
            x = xp.where(x > 0, x, 0.05 * x)
    return x


def learn(make, evaluate, net, steps: int, rate: float = 2e-3, seed: int = 0, say=None, every: int = 500):
    """Adam on the squared error between foreseen and real wrongness. ``make(rng)`` gives a
    batch (x, y, weight); ``evaluate(net)`` a number, lower is better: the best net seen is kept."""
    import jax
    import jax.numpy as jnp
    import optax

    opt = optax.adamw(optax.cosine_decay_schedule(rate, steps, 0.02), weight_decay=1e-3)
    loss = lambda n, x, y, w: jnp.sum(w * (play(n, x, jnp)[..., 0] - y) ** 2) / jnp.sum(w)  # noqa: E731

    @jax.jit
    def step(n, state, x, y, w):
        v, g = jax.value_and_grad(loss)(n, x, y, w)
        up, state = opt.update(g, state, n)
        return optax.apply_updates(n, up), state, v

    rng, state, best, kept = np.random.default_rng(seed), opt.init(net), np.inf, net
    for k in range(1, steps + 1):
        net, state, v = step(net, state, *(jnp.asarray(q, jnp.float32) for q in make(rng)))
        if k % every == 0 or k == steps:
            score = evaluate([(np.asarray(a), np.asarray(b)) for a, b in net])
            if say:
                say(k, float(v), score)
            if score < best:
                best, kept = score, [(np.asarray(a), np.asarray(b)) for a, b in net]
    return kept, best


class Learned(NamedTuple):
    whole: list  # which dials will be least wrong on later days: learned from its own mistakes
    corner: list  # who goes first at a junction: the same
    names: list  # candidate c: (share, follow, drop) named by networks that were told the answers in practice

    def save(self, path):
        nets = [self.whole, self.corner, *self.names]
        np.savez_compressed(path, **{f"{n}_{i}": a for n, net in enumerate(nets) for i, a in enumerate(q for pair in net for q in pair)})


def read(path) -> Learned:
    with np.load(path) as f:
        nets = [[(f[f"{n}_{i}"], f[f"{n}_{i + 1}"]) for i in range(0, 6, 2)] for n in range(5)]
    return Learned(nets[0], nets[1], nets[2:])


def learned(nets: Learned | None, d, rec, watched: int, rng, first: int = 64, more: int = 24) -> dict:
    """Beliefs formed from one record, each (share, follow, drop) and rights of way (links,) or None:

    - ``replayed`` (candidate b): the dials that replay the watched days best; it has none for the junctions;
    - ``named`` (c): the dials named by networks that were told the answers in practice;
    - ``network`` (d): dials, junctions, dials again, junctions again, the networks choosing each time;
    - ``watched`` (e): the same without a network, each junction by evidence that holds from day to day.

    Without ``nets`` only the first and the last. If no advice was shown on the watched days, how much of it
    drivers count comes back as ``watching.UNKNOWN``; the networks cannot be asked then: they practised with trials."""
    if nets is not None and not wa.shown(rec):
        raise ValueError("the networks practised on days with advice")
    B, J = wa.replay(d, rec, rng, first, more)
    start = B[np.argmin(wa.score(J))]
    number, group = wa.rivals(d.g)
    cap = np.asarray(d.g.cap)
    seed = int(rng.integers(2**31))

    def by_network(belief, _):
        past = wa.local(d, rec, belief, number, group)
        x, _ = seen_corner(past, cap, number, group, watched)
        say = play(nets.corner, x.astype(np.float32))[..., 0]
        return wa.options(cap, number, group, np.where(np.isfinite(wa.gains(past, number, group)), say, np.inf))

    def by_evidence(belief, base):
        return wa.options(cap, number, group, wa.lasting(wa.evidence(d, rec, belief, base)))

    def form(rights, worth):
        right = rights(start, np.ones(d.n))
        b2, j2 = wa.replay_again(d, rec, np.random.default_rng(seed), start, right, more)
        belief = b2[np.argmin(worth(b2, j2))]
        return belief, rights(belief, right)

    out = {"replayed": (start, None), "watched": form(by_evidence, lambda b, j: wa.score(j))}
    if not wa.shown(rec):
        out = {k: (np.where([False, True, False], wa.UNKNOWN, b), r) for k, (b, r) in out.items()}
    if nets is None:
        return out
    n = [float(play(q, seen_whole(J[:32], watched).astype(np.float32))[0]) for q in nets.names]
    named = np.clip([np.exp(SCALE * n[0]), n[1], 0.3 * n[2]], (0.05, 0, 0), (1, 1, 0.35))
    return {**out, "named": (named, None), "network": form(by_network, lambda b, j: play(nets.whole, asked_whole(b, j, watched).astype(np.float32))[:, 0])}
