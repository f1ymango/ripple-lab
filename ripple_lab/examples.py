"""Small textbook networks with known answers, used as tests and for E0."""

from __future__ import annotations

from .network import Link, Network


def braess(demand: float = 4000.0, bridge_b: float = 10.0) -> Network:
    """The four-node Braess network.

    Two routes, S-A-E and S-B-E, each have one congestible link (x/100 minutes)
    and one fixed 45-minute link. The bridge A->B costs ``bridge_b * x/4000``
    minutes. At the default 4,000 trips and without the bridge, UE splits
    demand evenly at 65 minutes each. With a cheap bridge, UE sends most
    drivers over it and everyone is slower.
    """
    return Network(
        links=(
            Link("S-A", "S", "A", a=0.0, b=40.0, capacity=4000.0),
            Link("A-E", "A", "E", a=45.0, b=0.0, capacity=4000.0),
            Link("S-B", "S", "B", a=45.0, b=0.0, capacity=4000.0),
            Link("B-E", "B", "E", a=0.0, b=40.0, capacity=4000.0),
            Link("A-B", "A", "B", a=0.0, b=bridge_b, capacity=4000.0),
        ),
        demand={("S", "E"): demand},
    )


def braess_without_bridge(demand: float = 4000.0) -> Network:
    return braess(demand).without_link("A-B")


def two_parallel_routes(demand: float = 4000.0) -> Network:
    """Negative control: two parallel congestible routes and no paradox."""
    return Network(
        links=(
            Link("S-A", "S", "A", a=10.0, b=20.0, capacity=2000.0, p=2),
            Link("A-E", "A", "E", a=5.0, b=0.0, capacity=2000.0),
            Link("S-B", "S", "B", a=15.0, b=10.0, capacity=2000.0, p=2),
            Link("B-E", "B", "E", a=5.0, b=0.0, capacity=2000.0),
        ),
        demand={("S", "E"): demand},
    )
