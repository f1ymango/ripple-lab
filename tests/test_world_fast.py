"""The compiled world model gives what the JAX version gives."""

import subprocess
import sys
import time

import jax
import numpy as np
import pytest

pytest.importorskip("ziglang")

from ripple_lab import closure, settings  # noqa: E402
from ripple_lab import world_core as wc  # noqa: E402
from ripple_lab import world_data as data  # noqa: E402
from ripple_lab import world_fast as wf  # noqa: E402
from ripple_lab import world_model as wm  # noqa: E402
from ripple_lab.generators import grid  # noqa: E402

RUNS, MINUTES = 20, 30  # 20 runs: one full group of 16 and one completed by repeats


def loud(seed):
    p = closure.init(seed)
    rng = np.random.default_rng(seed)
    for k in ("move_out", "link_out"):
        p[k]["w"] = rng.normal(0, 0.5, p[k]["w"].shape).astype(np.float32)
    return p


@pytest.mark.parametrize("learned", [False, True])
def test_same_as_jax(learned):
    sc = grid(2, 4, "route_choice")
    ends = [(l["from_node_id"], l["to_node_id"]) for l in sc["link"]]
    moves = [(i, j) for i, a in enumerate(ends) for j, b in enumerate(ends) if a[1] == b[0]]
    g = wc.graph(sc, [i for i, _ in moves], [j for _, j in moves])
    r = wm.routes(sc)
    net, rng = settings.Network(sc), np.random.default_rng(0)
    runs = [settings.training_run(rng, net, MINUTES // 5)[0] for _ in range(RUNS)]
    s = tuple(np.stack([np.asarray(getattr(x, k), np.float32) for x in runs]) for k in ("gate", "open_", "shut", "advice"))
    a = rng.uniform(0, 1.5, (RUNS, MINUTES * 12, r.od.shape[0])).astype(np.float32)
    p = loud(0) if learned else None
    c = closure.correct(p) if learned else None
    f = jax.jit(jax.vmap(lambda x, *y: wm.rollout(g, r, x, y, c, w=wm.start(g, r))[1:4]))
    on, _, spent = (np.array(x) for x in f(a, *s))
    fast, end = wf.rollout(wf.prepare(g, r), a, s, p)
    np.testing.assert_allclose(fast.sum(1), spent.sum(1), rtol=5e-3)
    # single precision: a tie between two routes may fall either way in a run
    close = np.abs(end - on[:, -1]).max(1) < 0.5
    assert close.mean() >= 0.9


def test_correction_reaches_the_measured_state():
    """Corrected to its own state nothing changes; corrected to another run's
    counts, the run moves most of the way there (demand stays its own)."""

    sc = grid(1, 4, "route_choice")
    g, r = data.graph(sc)
    net, pre = settings.Network(sc), wf.prepare(g, r)
    s = settings.neutral(net, 12)
    x = tuple(np.asarray(v, np.float32)[None] for v in (s.gate, s.open_, s.shut, s.advice))
    low, high = (data.arrivals(sc, k * np.asarray(s.level)[None]) for k in (0.6, 0.9))  # no entry queues
    counts = lambda a: np.stack([np.zeros(len(g.tf))] + [wf.rollout(pre, a, x, minutes=5 * p)[1][0] for p in range(1, 5)])  # noqa: E731
    quiet = np.zeros((5, len(net.origins)))
    plain, _ = wf.rollout(pre, high, x)
    same, _ = wf.rollout(pre, high, x, seen=(counts(high), quiet))
    np.testing.assert_allclose(same, plain, rtol=2e-2)
    off, _ = wf.rollout(pre, low, x)
    pulled, _ = wf.rollout(pre, low, x, seen=(counts(high), quiet))
    assert abs(pulled[0, 20] - plain[0, 20]) < 0.4 * abs(off[0, 20] - plain[0, 20])


def test_a_shared_past_changes_nothing():
    from ripple_lab import local_policy as lp

    sc = grid(1, 4, "route_choice")
    g, r = data.graph(sc)
    net, pre = settings.Network(sc), wf.prepare(g, r)
    rng = np.random.default_rng(0)
    many = [settings.neutral(net, 12) for _ in range(20)]
    for s in many:
        s.advice[net.inner[:5], :4] = 60.0  # the common past
        settings.pull(rng, net, s, "speed", 4)
        settings.pull(rng, net, s, "advice", 4)
    x = [np.stack([getattr(s, k) for s in many]).astype(np.float32) for k in ("gate", "open_", "shut", "advice")]
    a = data.arrivals(sc, 1.2 * np.asarray(many[0].level)[None])
    w = np.stack([lp.marginal(k % 3) for k in range(20)])
    for more in ({}, dict(policy=w, start=4)):
        whole, parts = (wf.rollout(pre, a, x, lines=True, shared=k, **more) for k in (0, 4))
        for u, v in zip(whole, parts):
            np.testing.assert_array_equal(u, v)


def test_many_processes_can_compile_at_once(tmp_path):
    """The first run of an experiment starts many workers before a kernel exists."""
    code = ("import sys, time; from pathlib import Path; from ripple_lab import world_fast as wf; wf.BUILD = Path(sys.argv[1]); "
            "time.sleep(max(0, float(sys.argv[2]) - time.time())); wf.library()")
    start = str(time.time() + 5)
    jobs = [subprocess.Popen([sys.executable, "-c", code, str(tmp_path), start], stderr=subprocess.PIPE, text=True) for _ in range(6)]
    for j in jobs:
        _, err = j.communicate(timeout=300)
        assert j.returncode == 0, err


def test_a_trace_and_records_of_their_own():
    """The trace ends where the run ends and its departures add up. Two candidates that read
    two records run as if each had been alone with its own."""
    sc = grid(1, 4, "route_choice")
    g, r = data.graph(sc)
    net = settings.Network(sc)
    s = settings.neutral(net, 12)
    a = data.arrivals(sc, np.stack([np.asarray(s.level), 1.2 * np.asarray(s.level)]))
    two = [np.repeat(np.asarray(x, np.float32)[None], 2, 0) for x in (s.gate, s.open_, s.shut, s.advice)]
    pre = wf.prepare(g, r)
    _, on, trace = wf.rollout(pre, a, two, trace=True)
    np.testing.assert_allclose(trace[:, -1, 0], on, atol=1e-3)
    entry = np.flatnonzero(np.asarray(g.origin) >= 0)
    away = trace[:, :, 1].sum(1)[:, entry]  # all that left the entries came in by them
    assert (away <= a.sum(1)[:, np.asarray(g.origin)[entry]] * 1.001).all() and away.sum() > 100
    rng, n, O = np.random.default_rng(0), len(g.tf), a.shape[2]
    seen = np.concatenate([np.zeros((2, 1, n)), trace[:, :3, 0]], 1) * np.exp(rng.normal(0, 0.2, (2, 4, n)))
    wait = rng.uniform(0, 5, (2, 4, O))
    both = wf.rollout(pre, a, two, seen=(seen, wait), trace=True)[-1]
    for k in (0, 1):
        alone = wf.rollout(pre, a[k:k + 1], [x[k:k + 1] for x in two], seen=(seen[k], wait[k]), trace=True)[-1]
        np.testing.assert_allclose(both[k], alone[0], rtol=1e-4, atol=1e-2)
