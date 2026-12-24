"""The local policy inside the compiled world model, against its Python twin."""

import numpy as np
import pytest

pytest.importorskip("ziglang")

from ripple_lab import local_policy as lp
from ripple_lab import settings
from ripple_lab import world_data as data
from ripple_lab import world_fast as wf
from ripple_lab.generators import grid


@pytest.fixture(scope="module")
def made():
    sc = grid(1, 4, "route_choice")
    g, r = data.graph(sc)
    net = settings.Network(sc)
    s = settings.neutral(net, 12)
    a = data.arrivals(sc, 1.2 * np.asarray(s.level)[None])
    return net, g, r, wf.prepare(g, r), a, tuple(np.asarray(x, np.float32)[None] for x in (s.gate, s.open_, s.shut, s.advice))


def test_no_weights_no_effect(made):
    _, _, _, pre, a, s = made
    plain, on = wf.rollout(pre, a, s)
    zero, on2, line = wf.rollout(pre, a, s, policy=np.zeros((1, lp.size(4))), lines=True)
    np.testing.assert_array_equal(plain, zero)
    assert line.shape == (1, len(pre["od"])) and (line >= 0).all()


@pytest.mark.parametrize("seed", [0, 1])
def test_inside_equals_outside(made, seed):
    """Play the rule from outside, one period at a time (each prefix run
    again), and compare with the kernel's own feedback."""
    _, g, r, pre, a, s = made
    rng = np.random.default_rng(seed)
    w = lp.marginal(2.0, 0.3, hidden=3) + rng.normal(0, 0.2, lp.size(3)).astype(np.float32)
    rule = lp.Rule(g, r, w, start=1)
    x = [q.copy() for q in s]
    from ripple_lab import world_model as wm
    import jax

    play = jax.jit(lambda st: wm.rollout(g, r, jax.numpy.asarray(a[0]), tuple(q[0] for q in st), w=wm.start(g, r)))
    for p in range(12):
        out = play(x)
        on = np.zeros(len(g.tf)) if p == 0 else np.array(out[1][5 * p - 1])
        left = np.zeros(len(g.tf)) if p == 0 else np.array(out[5][5 * p - 1])
        advice, gate = rule(on, left, x[1][0][:, p])
        x[3][0][:, p], x[0][0][:, p] = advice, gate
    outside, _ = wf.rollout(pre, a, x)
    inside, _ = wf.rollout(pre, a, s, policy=w[None], start=1)
    assert abs(inside.sum() - wf.rollout(pre, a, s)[0].sum()) > 1.0  # it does something
    np.testing.assert_allclose(inside.sum(1), outside.sum(1), rtol=2e-3)
