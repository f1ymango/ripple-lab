"""Known answers for the world model, K1-K5 of docs/e3-world-model.md, with
corrections from random weights: they hold whatever is learned."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ripple_lab import closure, settings
from ripple_lab import world_core as wc
from ripple_lab import world_model as wm
from ripple_lab.generators import grid

MINUTES = 30


@pytest.fixture(scope="module")
def net():
    sc = grid(1, 4, "route_choice")
    ends = [(l["from_node_id"], l["to_node_id"]) for l in sc["link"]]
    moves = [(i, j) for i, a in enumerate(ends) for j, b in enumerate(ends) if a[1] == b[0]]
    g = wc.graph(sc, [i for i, _ in moves], [j for _, j in moves])
    return sc, g, wm.routes(sc)


def loud(seed=0):
    """Weights whose corrections are far from zero."""
    p = closure.init(seed)
    rng = np.random.default_rng(seed)
    for k in ("move_out", "link_out"):
        p[k]["w"] = jnp.asarray(rng.normal(0, 2.0, p[k]["w"].shape), jnp.float32)
    return p


def play(g, r, setting, arrivals, params):
    f = closure.correct(params) if params is not None else None
    return jax.jit(lambda a, *s: wm.rollout(g, r, a, s, f, w=wm.start(g, r)))(arrivals, *setting)


def inputs(sc, r, seed, rate=1.0):
    n = settings.Network(sc)
    s, _ = settings.training_run(np.random.default_rng(seed), n, MINUTES // 5)
    a = np.random.default_rng(seed).uniform(0, 1.2 * rate, (MINUTES * 12, r.od.shape[0])).astype(np.float32)
    return tuple(np.asarray(x, np.float32) for x in (s.gate, s.open_, s.shut, s.advice)), a


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_k1_conservation(net, seed):
    sc, g, r = net
    s, a = inputs(sc, r, seed)
    w, on, queue, _, _ = play(g, r, s, a, loud(seed))
    up, dn = np.array(w.core.up[-1], float), np.array(w.core.dn[-1], float)
    entered, gone = up[g.origin >= 0].sum(), dn[g.exit].sum()
    total = a.sum(dtype=float)
    assert entered + np.array(queue[-1], float).sum() == pytest.approx(total, rel=1e-5)
    assert entered - gone == pytest.approx(np.array(on[-1], float).sum(), abs=1e-5 * total)


def test_k2_empty_stays_empty(net):
    sc, g, r = net
    s, a = inputs(sc, r, 0, rate=0.0)
    _, on, queue, spent, _ = play(g, r, s, a, loud())
    assert float(jnp.abs(on).max()) == 0.0 and float(queue.max()) == 0.0 and float(spent.max()) == 0.0


def test_k3_a_closed_link_takes_nobody_in(net):
    sc, g, r = net
    s, a = inputs(sc, r, 3)
    k = int(settings.Network(sc).closable()[5])
    s[2][k, :] = 1.0
    w, on, _, _, _ = play(g, r, s, a, loud())
    assert float(w.core.up[-1][k]) == 0.0 and float(on[:, k].max()) == 0.0


@pytest.mark.parametrize("seed", [4, 5])
def test_k4_links_stay_between_empty_and_full(net, seed):
    sc, g, r = net
    s, a = inputs(sc, r, seed, rate=3.0)
    _, on, _, _, beta = play(g, r, s, a, loud(seed))
    assert float(on.min()) >= -1e-3
    assert float((on - g.store).max()) <= 1e-2
    out = np.zeros((beta.shape[0], len(g.tf)))
    for m, i in enumerate(g.mi):
        out[:, i] += np.array(beta[:, m])
    np.testing.assert_allclose(out[:, ~g.exit], 1.0, atol=1e-5)


def test_k5_relabelling_links_changes_nothing(net):
    sc, g, r = net
    s, a = inputs(sc, r, 6, rate=0.5)
    perm = np.random.default_rng(0).permutation(len(g.tf))  # new position k holds old link perm[k]
    new = np.argsort(perm)
    order = np.random.default_rng(1).permutation(len(g.mi))
    links = [x[perm] for x in g[:g._fields.index("mi")]]
    g2 = wc.Graph(*links, *wc.movements(new[g.mi][order], new[g.mj][order], len(perm)))
    r2 = r._replace(free_s=r.free_s[perm], kc=r.kc[perm], wave=r.wave[perm], ends_at=r.ends_at[perm])
    p = loud()
    _, on, _, spent, _ = play(g, r, s, a, p)
    _, on2, _, spent2, _ = play(g2, r2, tuple(x[perm] for x in s), a, p)
    np.testing.assert_allclose(np.array(spent), np.array(spent2), rtol=1e-3)
    np.testing.assert_allclose(np.array(on)[:, perm], np.array(on2), atol=0.2)


def test_untrained_correction_changes_nothing(net):
    sc, g, r = net
    s, a = inputs(sc, r, 7)
    x, y = play(g, r, s, a, None), play(g, r, s, a, closure.init(0))
    np.testing.assert_allclose(np.array(x[3]), np.array(y[3]), rtol=1e-4)
