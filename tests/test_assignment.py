import numpy as np
import pytest

from ripple_lab.assignment import solve
from ripple_lab.examples import braess, braess_without_bridge, two_parallel_routes


def used_path_costs(network, result):
    costs = network.travel_time(result.link_flow)
    out = []
    for od, paths in result.paths.items():
        for path, flow in zip(paths, result.path_flow[od]):
            if flow > 1e-9:
                out.append(float(np.sum(costs[list(path)])))
    return out


def test_braess_without_bridge_splits_evenly():
    net = braess_without_bridge()
    result = solve(net)
    flows = dict(zip(net.link_ids, result.link_flow))
    assert flows["S-A"] == pytest.approx(2000)
    assert flows["S-B"] == pytest.approx(2000)
    assert result.total_travel_time == pytest.approx(4000 * 65)


def test_braess_with_free_bridge_everyone_takes_it():
    result = solve(braess(bridge_b=0.0))
    assert result.total_travel_time == pytest.approx(4000 * 80)


def test_braess_with_priced_bridge_matches_hand_solution():
    # Symmetric UE: f on each outer route, 4000 - 2f on the bridge route.
    # 85 - f/100 = 90 - 0.025 f  ->  f = 1000/3, route time 245/3 minutes.
    net = braess(bridge_b=10.0)
    result = solve(net)
    flows = dict(zip(net.link_ids, result.link_flow))
    assert flows["A-B"] == pytest.approx(4000 - 2000 / 3)
    assert result.total_travel_time == pytest.approx(4000 * 245 / 3)


@pytest.mark.parametrize("net", [braess(), braess(bridge_b=0.0), two_parallel_routes()])
def test_ue_used_routes_have_equal_minimal_cost(net):
    result = solve(net)
    costs = used_path_costs(net, result)
    assert max(costs) - min(costs) < 1e-6
    assert result.relative_gap < 1e-9


@pytest.mark.parametrize("net", [braess(), braess(bridge_b=0.0), two_parallel_routes()])
def test_system_optimum_is_never_worse_than_ue(net):
    ue, so = solve(net, "ue"), solve(net, "so")
    assert so.total_travel_time <= ue.total_travel_time + 1e-6
    total_demand = sum(net.demand.values())
    assert so.link_flow.sum() >= total_demand - 1e-6


def test_so_on_braess_beats_the_no_bridge_network():
    # SO can always ignore the bridge, so it can be no worse than 260,000.
    assert solve(braess(), "so").total_travel_time <= 4000 * 65 + 1e-6


def test_price_of_anarchy_reaches_the_four_thirds_bound():
    # Affine link costs bound UE/SO by 4/3 (Roughgarden & Tardos, 2002). With a
    # free bridge and 4,500 trips, UE sends everyone over it (4500/50 = 90 min,
    # J = 405,000) while SO keeps 2,250 on each outer route (J = 303,750).
    net = braess(demand=4500, bridge_b=0.0)
    ue, so = solve(net, "ue"), solve(net, "so")
    assert ue.total_travel_time == pytest.approx(405_000)
    assert so.total_travel_time == pytest.approx(303_750)
    assert ue.total_travel_time / so.total_travel_time == pytest.approx(4 / 3)


@pytest.mark.parametrize("demand", [500, 2000, 3500, 5000, 8000, 11000])
@pytest.mark.parametrize("bridge_b", [0.0, 10.0, 40.0])
def test_price_of_anarchy_never_exceeds_four_thirds(demand, bridge_b):
    net = braess(demand=demand, bridge_b=bridge_b)
    ratio = solve(net, "ue").total_travel_time / solve(net, "so").total_travel_time
    assert 1 - 1e-9 <= ratio <= 4 / 3 + 1e-9


def test_disconnected_demand_is_reported():
    net = braess().without_link("S-A").without_link("S-B")
    with pytest.raises(ValueError, match="no route"):
        solve(net)
