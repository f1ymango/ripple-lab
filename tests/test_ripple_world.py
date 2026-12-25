"""Known answers for the world model's ripple map (docs/ripple-map-gradient.md)."""

import numpy as np
import pytest

from ripple_lab import ripple_world as rw
from ripple_lab import settings
from ripple_lab import world_data as data
from ripple_lab.generators import grid


@pytest.fixture(scope="module")
def made():
    sc = grid(1, 4, "route_choice")
    g, r = data.graph(sc)
    net = settings.Network(sc)
    s = settings.neutral(net, 12)
    a = data.arrivals(sc, 1.2 * np.asarray(s.level)[None])[0]
    s = tuple(np.asarray(x, np.float32) for x in (s.gate, s.open_, s.shut, s.advice))
    # links held at 60% of capacity, so that some bind and none is at a kink
    s[1][net.inner] = 0.6
    return net, g, r, a, s


def test_forward_equals_reverse(made):
    net, g, r, a, s = made
    slope = rw.slopes(g, r, a, s)
    top = np.argsort(-np.abs(slope.sum(1)))[:4]
    d = np.zeros((4, *s[1].shape))
    d[np.arange(4), top, 3:] = -0.1
    dJ, _ = rw.gradient(g, r, a, s, d)
    np.testing.assert_allclose(dJ, -0.1 * slope[top, 3:].sum(1), rtol=2e-2)
    assert np.abs(dJ).max() > 0


def test_gradient_is_the_small_change_limit(made):
    """Minutes 15-20 only: the lever starts there and routes are next chosen
    at minute 20, so no route can change."""
    _, g, r, a, s = made
    a, s = a[:240], tuple(x[:, :4] for x in s)
    slope = rw.slopes(g, r, a, s)[:, 3]
    top = np.argsort(-np.abs(slope))[:5]
    size = 5e-3
    many = [np.repeat(x[None], 11, axis=0).copy() for x in s]
    for k, l in enumerate(top):
        many[1][1 + 2 * k, l, 3] += size
        many[1][2 + 2 * k, l, 3] -= size
    dJ, _ = rw.perturbed(g, r, a, many)
    np.testing.assert_allclose((dJ[0::2] - dJ[1::2]) / (2 * size), slope[top], rtol=0.1)


def test_narrowing_the_only_way_out_costs_time(made):
    net, g, r, a, s = made
    many = [np.repeat(x[None], 2, axis=0).copy() for x in s]
    busiest = net.gates[0]
    many[0][1, busiest, 3:] = 0.1
    dJ, per = rw.perturbed(g, r, a, many)
    assert dJ[0] > 0 and per.shape == (1, len(g.tf))
