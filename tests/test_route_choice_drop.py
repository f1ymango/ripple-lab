"""R2: dynamic route choice with the capacity drop, against declared answers.

Known answers from ripple_lab.known_answers with the bottleneck discharging
(1 - 0.1) x 1,800 = 1,620 veh/h; tolerances declared in
docs/route-choice-r2.md before the first run and used here unchanged.
"""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from ripple_lab import scenario as spec
from ripple_lab.engine_unsim import Engine
from ripple_lab.known_answers import braess, two_routes

SCEN = Path(__file__).resolve().parents[1] / "scenarios"
WIN = (90, 150)
DROP = 0.1
C = (1 - DROP) * 1800
K3, K4 = two_routes(c1=C), braess(c=C)
OSCILLATION = ("hard DUO with the multipoint estimator lets the short queue drain between route switches, so "
               "the bottleneck is under-used (already in R1 without the drop); see docs/route-choice-r2.md")


def _engine(name, variant=None, drop=DROP, **behaviour):
    sc = copy.deepcopy(spec.load(SCEN / name, variant))
    sc.setdefault("physics", {})["capacity_drop"] = drop
    sc["behaviour"].update(behaviour)
    spec.validate(sc)
    return Engine(sc)


def _within(x, target, rel):
    return abs(x - target) <= rel * target * (1 + 1e-9)


# ---------------------------------------------------------------- K1 reduction
@pytest.mark.parametrize("name, variant", [("two_routes.json", None), ("braess_dynamic.json", "bridge")])
def test_k1_no_drop_equals_unsim_duo(name, variant):
    e = _engine(name, variant, drop=0.0)
    a = e.run(drop="ltm").metrics["total_time_spent_veh_h"]
    b = e.simulate_jax().metrics["total_time_spent_veh_h"]
    assert abs(a - b) <= 1e-12 * b


# ---------------------------------------------------------------- K2, K5 one path
def _one_path(model, ramp=False):
    with open(SCEN / "two_routes.json", encoding="utf-8") as f:
        raw = json.load(f)
    raw.pop("variants")
    raw["link"] = [l for l in raw["link"] if l["link_id"] not in ("a2", "b2")]
    raw["node"] = [n for n in raw["node"] if n["node_id"] != "X2"]
    raw["demand"][0]["profile"] = {"minutes": [0, 150], "veh_h": [1500 if ramp else 2000] * 2}
    raw["events"] = [{"event_id": "crash", "type": "lane_closure", "link_id": "a1", "start_lr": 0, "end_lr": 3000,
                      "lanes_open": 1, "start_min": 20, "end_min": 40}]
    raw["physics"] = {"capacity_drop": DROP, "merge_priority": 0.75}
    if ramp:
        raw["node"].append({"node_id": "OR", "x_coord": 2.5, "y_coord": 1.0})
        raw["link"].append({"link_id": "R", "from_node_id": "OR", "to_node_id": "X1", "directed": True,
                            "facility_type": "on_ramp", "length": 0.3, "lanes": 1, "free_speed": 60,
                            "capacity": 1800, "rpl_storage": 50})
        raw["demand"].append({"origin_node_id": "OR", "destination_node_id": "E",
                              "profile": {"minutes": [0, 150], "veh_h": [600, 600]}})
        raw["levers"] = [{"lever_id": "meter", "type": "ramp_meter", "link_id": "R"}]
    raw["behaviour"] = {"model": model} if model == "fixed_splits" else {"model": model, "update_interval_s": 60}
    return Engine(spec.from_dict(raw))


def _same(a, b):
    assert np.abs(a.arr - b.arr).max() <= 1e-9 * a.arr.max()
    assert np.abs(a.dep - b.dep).max() <= 1e-9 * a.dep.max()


def test_k2_one_path_equals_fixed_splits():
    a = _one_path("fixed_splits").run(drop="ltm")
    b = _one_path("dynamic_user_optimum").run(drop="ltm")
    assert a.dropped.any()  # the closure does cause a breakdown
    _same(a, b)


def test_k5_ramp_storage_equals_fixed_splits():
    meter = lambda obs: {"meter": 200.0}  # noqa: E731  (tight, so storage overrides it)
    a = _one_path("fixed_splits", ramp=True).run(meter, drop="ltm", storage=True)
    b = _one_path("dynamic_user_optimum", ramp=True).run(meter, drop="ltm", storage=True)
    assert a.dropped.any()
    _same(a, b)


# ---------------------------------------------------------------- K3 two routes
@pytest.fixture(scope="module")
def k3():
    return {m: _engine("two_routes.json", v).run(drop="ltm")
            for v, m in ((None, "avg_density"), ("multipoint", "multipoint"))}


@pytest.mark.parametrize("method, rel", [
    ("avg_density", 0.15),
    pytest.param("multipoint", 0.20, marks=pytest.mark.xfail(strict=True, reason=OSCILLATION))])
def test_k3_two_routes_flows(k3, method, rel):
    r = k3[method]
    assert _within(r.link_outflow_veh_h("b1", *WIN), C, 0.01)
    assert _within(r.link_inflow_veh_h("a2", *WIN), K3["route2_veh_h"], 0.05)


@pytest.mark.parametrize("method, rel", [("avg_density", 0.15), ("multipoint", 0.20)])
def test_k3_two_routes_queue(k3, method, rel):
    assert _within(k3[method].link_vehicles("a1", *WIN), K3[method]["vehicles"], rel)


# ---------------------------------------------------------------- K4 Braess
@pytest.mark.parametrize("variant, method, rel", [
    ("bridge", "avg_density", 0.15),
    pytest.param("bridge_multipoint", "multipoint", 0.10, marks=pytest.mark.xfail(strict=True, reason=OSCILLATION))])
def test_k4_bridge(variant, method, rel):
    r = _engine("braess_dynamic.json", variant).run(drop="ltm")
    assert _within(r.link_inflow_veh_h("A-B", *WIN), K4["bridge_veh_h"], 0.10)
    assert _within(r.mean_travel_time_s(*WIN), K4[method]["mean_true_s"], rel)


@pytest.mark.parametrize("variant", ["bridge", "bridge_multipoint"])
def test_k4_bridge_flow(variant):
    """The flow split is right even where the travel time misses."""
    r = _engine("braess_dynamic.json", variant).run(drop="ltm")
    assert _within(r.link_inflow_veh_h("A-B", *WIN), K4["bridge_veh_h"], 0.10)


def test_k4_no_bridge_logit_no_breakdown():
    r = _engine("braess_dynamic.json", logit_temperature_s=60).run(drop="ltm")
    assert _within(r.mean_travel_time_s(*WIN), K4["no_bridge_s"], 0.01)
