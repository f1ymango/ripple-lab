"""R1: dynamic route choice in the UNsim engine, against hand-derived answers.

Known answers come from ripple_lab.known_answers; tolerances were declared in
docs/route-choice-r1.md before the first run and are used here unchanged.
Measurement window 90-150 min (demand is constant from 0 to 150 min).
"""

import copy
from pathlib import Path

import numpy as np
import pytest

from ripple_lab import scenario as spec
from ripple_lab.engine_unsim import Engine
from ripple_lab.known_answers import braess, two_routes
from ripple_lab.scenario import ScenarioError

SCEN = Path(__file__).resolve().parents[1] / "scenarios"
WIN = (90, 150)
T1, T3 = two_routes(), braess()


def _run(name, variant=None):
    e = Engine(spec.load(SCEN / name, variant))
    return e, e.run()


def _within(x, target, rel):
    return abs(x - target) <= rel * target * (1 + 1e-9)


# ---------------------------------------------------------------- T1 two routes
@pytest.mark.parametrize("variant, method, rel", [(None, "avg_density", 0.15), ("multipoint", "multipoint", 0.20)])
def test_t1_two_routes(variant, method, rel):
    _, r = _run("two_routes.json", variant)
    assert _within(r.link_inflow_veh_h("a2", *WIN), T1["route2_veh_h"], 0.05)
    assert _within(r.link_vehicles("a1", *WIN), T1[method]["vehicles"], rel)


def test_t1_estimators_order():
    """The average-density estimator lets a longer queue build than multipoint."""
    _, r_avg = _run("two_routes.json")
    _, r_mp = _run("two_routes.json", "multipoint")
    assert r_avg.link_vehicles("a1", *WIN) > r_mp.link_vehicles("a1", *WIN)


# ---------------------------------------------------------------- T2 Daganzo
def test_t2_daganzo_spillback():
    e, r = _run("daganzo_spillback.json")
    assert r.arr[e.index["a2"], -1] < 1.0
    assert _within(r.link_outflow_veh_h("b1", *WIN), 1800.0, 0.01)
    k0, k1 = r._window(*WIN)
    up = lambda k: r.occupancy[e.index["in"], k] + r.origin_queue[:, k].sum()  # noqa: E731
    growth = (up(k1 - 1) - up(k0)) / ((k1 - 1 - k0) * e.dt) * 3600
    assert _within(growth, 900.0, 0.05)


# ---------------------------------------------------------------- T3 dynamic Braess
@pytest.mark.parametrize("variant, method, rel", [("bridge", "avg_density", 0.15),
                                                  ("bridge_multipoint", "multipoint", 0.10)])
def test_t3_bridge(variant, method, rel):
    _, r = _run("braess_dynamic.json", variant)
    assert _within(r.link_inflow_veh_h("A-B", *WIN), T3["bridge_veh_h"], 0.10)
    assert _within(r.mean_travel_time_s(*WIN), T3[method]["mean_true_s"], rel)


@pytest.mark.parametrize("variant", [
    pytest.param(None, marks=pytest.mark.xfail(strict=True, reason=(
        "declared tolerance missed: hard DUO with symmetric routes sends each 60 s period's flow down "
        "one route, above its bottleneck, so queues form without the bridge (+12% over 342 s); "
        "see docs/route-choice-r1.md"))),
    "multipoint", "fixed"])
def test_t3_no_bridge(variant):
    _, r = _run("braess_dynamic.json", variant)
    tt = r.mean_travel_time_s(*WIN)
    assert T3["no_bridge_s"] * 0.99 <= tt <= T3["no_bridge_s"] * 1.10


@pytest.mark.parametrize("pair", [(None, "bridge"), ("multipoint", "bridge_multipoint")])
def test_t3_paradox_sign(pair):
    (_, without), (_, with_) = (_run("braess_dynamic.json", v) for v in pair)
    assert with_.mean_travel_time_s(*WIN) > without.mean_travel_time_s(*WIN)
    assert with_.metrics["total_time_spent_veh_h"] > without.metrics["total_time_spent_veh_h"]


def test_t3_instant_effect_is_zero():
    """Routes held fixed (nobody on the bridge): adding it changes nothing."""
    (_, a), (_, b) = _run("braess_dynamic.json", "fixed"), _run("braess_dynamic.json", "bridge_fixed")
    ta, tb = a.metrics["total_time_spent_veh_h"], b.metrics["total_time_spent_veh_h"]
    assert abs(ta - tb) <= 1e-9 * ta


# ---------------------------------------------------------------- T4 consistency
def _chain(model):
    raw = json_load("two_routes.json")
    raw.pop("variants")
    raw["link"] = [l for l in raw["link"] if l["link_id"] not in ("a2", "b2")]
    raw["node"] = [n for n in raw["node"] if n["node_id"] != "X2"]
    raw["events"] = [{"event_id": "crash", "type": "lane_closure", "link_id": "a1", "start_lr": 0, "end_lr": 3000,
                      "lanes_open": 1, "start_min": 20, "end_min": 40}]
    raw["behaviour"] = {"model": model} if model == "fixed_splits" else {"model": model, "update_interval_s": 60}
    return spec.from_dict(raw)


def json_load(name):
    import json

    with open(SCEN / name, encoding="utf-8") as f:
        return json.load(f)


def test_t4_one_path_fix_equals_duo():
    a, b = Engine(_chain("fixed_splits")).run(), Engine(_chain("dynamic_user_optimum")).run()
    assert np.abs(a.arr - b.arr).max() <= 1e-9 * a.arr.max()
    assert np.abs(a.dep - b.dep).max() <= 1e-9 * a.dep.max()


def test_t4_stepped_equals_whole_run():
    e = Engine(spec.load(SCEN / "braess_dynamic.json", "bridge"))
    W = e.world()
    e.advance(W, e.tsize)
    whole = np.array([lk.cum_arrival for lk in W.LINKS])
    assert np.abs(whole - e.run().arr).max() <= 1e-9 * whole.max()


def test_t4_python_equals_jax():
    e = Engine(spec.load(SCEN / "braess_dynamic.json", "bridge"))
    p, j = e.run(), e.simulate_jax()
    a, b = p.metrics["total_time_spent_veh_h"], j.metrics["total_time_spent_veh_h"]
    assert abs(a - b) <= 1e-6 * a


# ---------------------------------------------------------------- rejections
def _duo(**behaviour):
    raw = json_load("two_routes.json")
    raw["behaviour"] = {"model": "dynamic_user_optimum", **behaviour}
    return raw


@pytest.mark.parametrize("raw, message", [
    (_duo(travel_time="multipoint", logit_temperature_s=60), "logit"),
    (_duo(travel_time="fastest"), "travel_time"),
    (_duo(update_interval_s=0), "positive"),
    (_duo(splits=[]), "does not take"),
])
def test_spec_rejects(raw, message):
    with pytest.raises(ScenarioError, match=message):
        spec.from_dict(raw)


def test_spec_needs_destinations():
    raw = _duo()
    raw["demand"][0]["destination_node_id"] = None
    with pytest.raises(ScenarioError, match="destination"):
        spec.from_dict(raw)


def test_engine_rejects():
    sc = spec.from_dict(_duo(update_interval_s=65))
    with pytest.raises(ScenarioError, match="whole number"):
        Engine(sc)
    e = Engine(spec.from_dict(_duo()))
    with pytest.raises(ScenarioError, match="bolted-on CTM drop"):  # R2 combines only the LTM drop
        e.run(drop="ctm")
    ue = copy.deepcopy(json_load("braess.json"))
    with pytest.raises(ScenarioError, match="no dynamic user equilibrium"):
        Engine(spec.from_dict(ue))


def test_logit_runs_and_splits():
    """Logit DUO (avg-density times) runs and uses both routes."""
    _, r = _run_raw(_duo(update_interval_s=60, logit_temperature_s=60))
    assert r.link_inflow_veh_h("a2", *WIN) > 0 and r.link_inflow_veh_h("a1", *WIN) > 0


def _run_raw(raw):
    e = Engine(spec.from_dict(raw))
    return e, e.run()
