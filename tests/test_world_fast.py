"""The compiled world model gives what the JAX version gives."""

import jax
import numpy as np
import pytest

pytest.importorskip("numba")

from ripple_lab import closure, settings  # noqa: E402
from ripple_lab import world_core as wc  # noqa: E402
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
    f = jax.jit(jax.vmap(lambda x, *y: wm.rollout(g, r, x, y, c, sweeps=2, w=wm.start(g, r))[1:4]))
    on, _, spent = (np.array(x) for x in f(a, *s))
    fast, end = wf.rollout(wf.prepare(g, r), a, s, p)
    np.testing.assert_allclose(fast.sum(1), spent.sum(1), rtol=5e-3)
    # single precision: a tie between two routes may fall either way in a run
    close = np.abs(end - on[:, -1]).max(1) < 0.5
    assert close.mean() >= 0.9
