"""Batched runs (ripple_lab/rollout.py) against the engine, and each lever's
known answer."""

import numpy as np
import pytest

from ripple_lab import settings
from ripple_lab.engine_unsim import Engine
from ripple_lab.generators import grid
from ripple_lab.rollout import Batch

HORIZON = 1800.0


@pytest.fixture(scope="module")
def made():
    sc = grid(1, 4, "route_choice")
    b = Batch(sc, 5.0, HORIZON)
    return sc, b, settings.Network(sc)


def test_neutral_equals_engine(made):
    sc, b, _ = made
    c = b.one(b.neutral())
    run = Engine(sc, 5.0, HORIZON).run(drop="moving")
    at = np.arange(0, b.T + 1, b.every)
    for got, want in ((c.arr, run.arr), (c.dep, run.dep)):
        want = np.concatenate([np.zeros((want.shape[0], 1)), want], axis=1) if want.shape[1] == b.T else want
        np.testing.assert_allclose(np.array(got), want[:, at].T, atol=1e-8)


def test_turns_add_up(made):
    _, b, net = made
    s, _ = settings.training_run(np.random.default_rng(3), net, b.periods)
    c = b.one(s)
    into = np.zeros(b.n)
    np.add.at(into, b.move_out, np.array(c.turn[-1]))
    np.testing.assert_allclose(into[~net.entry], np.array(c.arr[-1])[~net.entry], atol=1e-8)


def test_shut_link_takes_nobody_in(made):
    _, b, net = made
    s = b.neutral()
    k = int(net.closable()[0])
    s.shut[k, 2:] = 1.0
    arr = np.array(b.one(s).arr[:, k])
    after = 2 * b.per // b.every
    assert arr[after] > 0 and arr[-1] == pytest.approx(arr[after], abs=1e-9)


def test_gate_holds_its_rate(made):
    _, b, net = made
    s = b.neutral()
    g = int(net.gates[0])
    s.level[:] = 1.5
    s.gate[g, :] = 0.1
    dep = np.array(b.one(s).dep[:, g])
    allowed = 0.1 * net.cap[g] * net.lanes[g] * HORIZON / 3600
    assert 0.9 * allowed <= dep[-1] <= allowed * (1 + 1e-9)


def test_advice_moves_drivers_off_a_link(made):
    _, b, net = made
    base = np.array(b.one(b.neutral()).arr[-1])
    k = int(net.inner[np.argmax(base[net.inner])])
    s = b.neutral()
    s.advice[k, :] = 300.0
    assert np.array(b.one(s).arr[-1])[k] < 0.7 * base[k]
