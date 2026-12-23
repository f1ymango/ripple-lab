"""Random demand, incidents and levers (ripple_lab/settings.py)."""

import numpy as np
import pytest

from ripple_lab import settings
from ripple_lab.generators import grid


@pytest.fixture(scope="module")
def net():
    return settings.Network(grid(1, 4, "route_choice"))


def test_same_seed_same_runs(net):
    a, b = (settings.training_run(np.random.default_rng(5), net, 12) for _ in range(2))
    assert a[1] == b[1]
    for x, y in zip(a[0], b[0]):
        np.testing.assert_array_equal(x, y)


def test_case_changes_levers_only(net):
    runs, notes = settings.candidates(np.random.default_rng(0), net, 12, 3, 16)
    assert len(runs) == 16 and notes[0]["levers"] == []
    for s in runs:
        np.testing.assert_array_equal(s.level, runs[0].level)  # same demand
        for x, y in zip(s, runs[0]):
            np.testing.assert_array_equal(x[:, :3], y[:, :3])  # nothing before minute 15
    assert {k["kind"] for n in notes for k in n["levers"]} == set(settings.LEVERS)


def test_demand_draw(net):
    rng = np.random.default_rng(0)
    x = np.array([np.median(settings.demand_level(rng, net, 12)) for _ in range(400)])
    assert 0.1 < np.mean(x > 1.05) < 0.3 and x.min() > 0.4 and x.max() < 1.6


def test_closable_links_leave_every_trip_a_way(net):
    from ripple_lab.generators import free_flow_paths

    for i in net.closable()[:5]:
        sc = {**net.sc, "link": [l for k, l in enumerate(net.sc["link"]) if k != i]}
        paths = free_flow_paths(sc)
        assert all(d in paths[o][0] for o, d in net.pairs)
