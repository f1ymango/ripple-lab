"""Route search on networks longer than they are wide (finding 1 of
docs/overnight-2026-12-24.md)."""

import numpy as np
import pytest

from ripple_lab.engine_unsim import Engine
from ripple_lab.scenario import UNITS, ScenarioError, from_dict


def ladder(rungs: int) -> dict:
    """One long road of ``rungs`` links beside a slower direct link, which is
    all a search cut short can find."""
    road = {"directed": True, "facility_type": "road", "lanes": 1, "capacity": 1800.0, "rpl_jam_density": 150.0}
    names = ["O"] + [f"N{i}" for i in range(rungs)] + ["D"]
    link = [{**road, "link_id": f"L{i}", "from_node_id": a, "to_node_id": b, "length": 0.2, "free_speed": 60.0}
            for i, (a, b) in enumerate(zip(names, names[1:]))]
    link.append({**road, "link_id": "slow", "from_node_id": "N0", "to_node_id": f"N{rungs - 1}",
                 "length": 0.2 * (rungs - 1), "free_speed": 30.0})
    return from_dict({"ripple_scenario": "0.1", "config": dict(UNITS), "node": [{"node_id": n} for n in names], "link": link,
                      "physics": {"capacity_drop": 0.1}, "behaviour": {"model": "dynamic_user_optimum"},
                      "demand": [{"origin_node_id": "O", "destination_node_id": "D",
                                  "profile": {"minutes": [0, 10], "veh_h": [600, 600]}}]})


@pytest.mark.parametrize("drop", ["ltm", "moving"])
def test_long_way_is_found(drop):
    e = Engine(ladder(30), 10.0, 1800.0)  # 32 nodes: UNsim would stop after 15 links
    r = e.run(drop=drop)
    assert r.arr[e.index["slow"], -1] == pytest.approx(0.0, abs=1e-9)
    total = sum(rate.sum() for _, _, rate in e.origins) * e.dt
    assert r.arr[e.index["L30"], -1] == pytest.approx(total, rel=1e-9)


def test_python_mode_refuses_long_trips():
    with pytest.raises(ScenarioError, match="route search stops"):
        Engine(ladder(30), 10.0, 1800.0).run()


def test_same_trees_as_unsim_on_compact_networks():
    from ripple_lab.generators import grid

    jm = Engine(grid(1, 4, "route_choice"), 5.0, 600.0).jax("rate", 60.0, drop=True)
    cost = jm.jnp.asarray(np.random.default_rng(0).uniform(5, 60, jm.config.n_links))
    (d0, n0), (d1, n1) = jm.ud.bellman_ford_all_dests(cost, jm.config), jm._trees(cost)
    far = np.array(d0) >= 1e14
    np.testing.assert_allclose(np.where(far, 0, d0), np.where(np.array(d1) >= 1e14, 0, d1), rtol=1e-12)
    np.testing.assert_array_equal(np.array(n0), np.array(n1))
