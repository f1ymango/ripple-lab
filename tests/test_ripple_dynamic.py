"""Ripple map v1 on UNsim: known answers from docs/ripple-map-v1.md."""

import pytest

from experiments import e2_engine_agreement as e2
from ripple_lab import ripple_dynamic as rd


def test_replayed_trees_reproduce_the_baseline():
    sc = e2.load("two_routes.json", "multipoint")
    trees = {}
    base = rd.unsim_run(sc, record=trees)
    again = rd.unsim_run(sc, replay=trees)
    assert again.metrics["total_time_spent_veh_h"] == pytest.approx(base.metrics["total_time_spent_veh_h"], rel=1e-12)


def test_fixed_splits_instant_equals_adapted():
    """Known answer 1: no route choice, so the two modes are one run."""
    sc = e2.load("e1_corridor.json")
    m = rd.ripple_map(sc, [("lane-1", f"M{k}") for k in (1, 5, 8)] + [("lane+1", "M8")])
    for x in m.levers:
        assert x.instant.dJ == x.adapted.dJ
        assert not x.flags["sign_flip"]


def test_braess_bridge_closure_is_a_paradox():
    """Known answer 2: closing the bridge lowers J by about 230 veh-h."""
    sc = e2.load("braess_dynamic.json", "bridge_multipoint", e2.SB_LONGER)
    x = rd.ripple_map(sc, [("close", "A-B")]).levers[0]
    assert x.adapted.dJ == pytest.approx(-230, rel=0.15)
    assert x.flags["paradox"]
    assert x.instant.dJ is None and "blocked" in x.instant.note


def test_two_routes_added_bottleneck_lane():
    """Known answer 3: adapted -135 and instant -90 veh-h (each ±20%)."""
    sc = e2.load("two_routes.json", "multipoint")
    x = rd.ripple_map(sc, [("lane+1", "b1")]).levers[0]
    assert x.adapted.dJ == pytest.approx(-135, rel=0.20)
    assert x.instant.dJ == pytest.approx(-90, rel=0.20)
    assert x.adapted.dJ < x.instant.dJ


def test_lag_follows_the_shock():
    """Known answer 4: a lane closed on M8 from minute 30 reaches M7 at once
    and M6 after about 10-13 minutes (declared 5-20)."""
    sc = e2.load("e1_corridor.json")
    lag = rd.ripple_map(sc, [("lane-1@30", "M8")]).levers[0].adapted.lag_min
    assert lag["M7"] <= 5
    assert 5 <= lag["M6"] <= 20
    assert lag["M6"] <= lag["M5"] <= lag["M4"] <= lag["M3"]  # the queue grows upstream in order


def test_perturbations():
    sc = e2.load("two_routes.json", "multipoint")
    assert any(ev["lanes_open"] == 1 for ev in rd.perturb(sc, ("lane-1", "a1"))["events"])
    assert next(l for l in rd.perturb(sc, ("lane+1", "b1"))["link"] if l["link_id"] == "b1")["lanes"] == 2
    assert "a2" not in [l["link_id"] for l in rd.perturb(sc, ("close", "a2"))["link"]]
    with pytest.raises(ValueError):
        rd.perturb(sc, ("lane-1", "b1"))  # one lane only
