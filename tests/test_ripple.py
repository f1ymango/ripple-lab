import pytest

from ripple_lab.examples import braess, two_parallel_routes
from ripple_lab.network import Link, Network
from ripple_lab.ripple import scan


def flagged(effects):
    return {(e.link_id, e.lever) for e in effects if e.counter_intuitive}


def test_e0_scan_flags_only_the_braess_bridge():
    effects = scan(braess())
    assert flagged(effects) == {("A-B", "capacity"), ("A-B", "closure")}


def test_closing_the_bridge_recovers_the_no_bridge_cost():
    effects = {(e.link_id, e.lever): e for e in scan(braess())}
    closure = effects[("A-B", "closure")]
    assert closure.adapted == pytest.approx(4000 * 65 - 4000 * 245 / 3)


def test_bridge_capacity_looks_helpful_until_drivers_react():
    effects = {(e.link_id, e.lever): e for e in scan(braess())}
    bridge = effects[("A-B", "capacity")]
    assert bridge.instant < 0 < bridge.adapted
    # The extra delay lands on the congestible links, not on the bridge itself.
    assert bridge.spillover > 0
    assert {"S-A", "B-E"} <= set(bridge.footprint)


@pytest.mark.parametrize("demand, paradox", [
    (2900, False), (3100, True), (8900, True), (9100, False),
])
def test_free_bridge_is_paradoxical_only_between_3000_and_9000(demand, paradox):
    # bridge_b = 0. All drivers take the bridge while q <= 4500, costing q/50
    # against q/200 + 45 without it: worse once q > 3000. Above 9000 the outer
    # links are so loaded that the bridge route is never the shortest.
    effects = {(e.link_id, e.lever): e for e in scan(braess(demand=demand, bridge_b=0.0))}
    assert effects[("A-B", "closure")].counter_intuitive is paradox


def test_negative_control_has_no_flags():
    assert flagged(scan(two_parallel_routes())) == set()


@pytest.mark.parametrize("net", [braess(), braess(bridge_b=0.0), two_parallel_routes()])
def test_system_optimal_routing_has_no_paradox(net):
    # Under SO, added capacity cannot raise the optimum and a closure cannot lower it.
    assert flagged(scan(net, behaviour="so")) == set()


def test_closures_that_keep_a_route_carry_no_note():
    effects = {(e.link_id, e.lever): e for e in scan(two_parallel_routes())}
    assert all(e.note == "" for e in effects.values())


def test_disconnecting_closure_is_reported_not_flagged():
    net = Network(links=(Link("S-E", "S", "E", a=1.0, b=1.0, capacity=10.0),),
                  demand={("S", "E"): 5.0})
    (capacity, closure) = scan(net)
    assert closure.adapted is None and not closure.counter_intuitive
    assert "no route" in closure.note


def test_capacity_factor_must_increase_capacity():
    with pytest.raises(ValueError):
        scan(braess(), capacity_factor=0.9)
