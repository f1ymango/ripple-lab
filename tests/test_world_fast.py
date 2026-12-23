"""The compiled world model gives what the JAX version gives."""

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
