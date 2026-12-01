"""SUMO adapter: network conversion, demand, routes, meters and measurements.

Skipped when SUMO is not installed (set SUMO_HOME).
"""

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from ripple_lab import scenario as spec
from ripple_lab import engine_sumo
from ripple_lab.engine_sumo import SumoEngine, VehicleType, sid

pytestmark = pytest.mark.skipif(not engine_sumo.available(), reason="SUMO not installed")

SCEN = __import__("pathlib").Path(__file__).resolve().parents[1] / "scenarios"


def _short(name, variant=None, minutes=20, **demand):
    sc = spec.load(SCEN / name, variant)
    for d in sc["demand"]:
        d["profile"] = {"minutes": [0, minutes], "veh_h": [demand.get("veh_h", 1000)] * 2} if "veh_h" in demand \
            else {"minutes": [0, minutes], "veh_h": [d["profile"]["veh_h"][0]] * 2}
    return sc


def test_network_matches_pieces(tmp_path):
    sc = spec.load(SCEN / "e1_corridor.json")
    se = SumoEngine(sc, VehicleType.for_jam(150, 1.3), workdir=tmp_path)
    net = ET.parse(tmp_path / "net.net.xml").getroot()
    edges = {e.get("id"): e for e in net.findall("edge") if e.get("function") != "internal"}
    for pc in se.e.all_pieces:
        for x in se.edges_of[pc.name]:
            assert x in edges
            assert len(edges[x].findall("lane")) == pc.lanes
    # mainline pieces keep their length; a metered ramp is split at the signal
    m1 = edges[sid(se.e.pieces["M1"][0].name)].find("lane")
    assert float(m1.get("length")) == pytest.approx(500, abs=1)
    assert len(se.edges_of["R1"]) == 2
    assert {j.get("type") for j in net.findall("junction") if j.get("id") in ("J1", "J2", "J3")} == {"zipper"}


def test_route_distribution_follows_splits(tmp_path):
    sc = spec.load(SCEN / "e1_corridor.json")
    se = SumoEngine(sc, VehicleType.for_jam(150, 1.3), workdir=tmp_path)
    paths = se._paths("N0")
    assert sum(p for _, p in paths) == pytest.approx(1.0)
    through = [p for edges, p in paths if edges[-1] == sid(se.e.pieces["M8"][-1].name)]
    assert through == [pytest.approx(0.88 ** 3)]


def test_vehicle_type_from_jam_density():
    vt = VehicleType.for_jam(150, 1.2)
    assert 1000 / (vt.length + vt.min_gap) == pytest.approx(150)


def test_vehicle_type_carries_model_and_extra_attributes(tmp_path):
    sc = spec.load(SCEN / "e1_corridor.json")
    vt = VehicleType.for_jam(150, 1.4, model="EIDM", extra=(("treaction", 1.0), ("taccmax", 3.0)))
    SumoEngine(sc, vt, workdir=tmp_path, step_s=0.5)
    el = ET.parse(tmp_path / "routes.rou.xml").getroot().find("vType")
    assert el.get("carFollowModel") == "EIDM"
    assert el.get("treaction") == "1.0" and el.get("taccmax") == "3.0" and el.get("tau") == "1.4"


def test_memory_gap_follows_treiber_helbing():
    # T(lambda) = T0 [beta + lambda (1 - beta)]: T0 on a free road, beta T0 in a jam
    m = engine_sumo.Memory(beta=1.8, tau_s=600)
    assert m.gap(1.0, 1.0) == pytest.approx(1.0)
    assert m.gap(1.0, 0.0) == pytest.approx(1.8)
    assert m.gap(0.9, 0.5) == pytest.approx(0.9 * 1.4)


def test_speed_limit_slows_its_area(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from test_speed_limits import road

    sc = road(minutes=20)
    sc["demand"][0]["profile"]["veh_h"] = [1500, 1500]
    se = SumoEngine(sc, VehicleType.for_jam(150, 1.4), horizon_s=30 * 60, workdir=tmp_path)
    r = se.run(0, speed_limits={"zone": 40.0})

    def speed(piece):  # km/h over minutes 8-20: flow / density
        occ = r.occupancy[piece][8:20].sum()
        return r.outflow[piece][8:20].sum() * 60 * 0.5 / occ if occ > 0 else float("nan")

    assert speed("U#5") < 40 * 1.3  # speedFactor spread around the limit
    assert speed("U#2") > 80
    assert r.metrics["teleports"] == 0


def test_demand_counts_match_unsim(tmp_path):
    sc = spec.load(SCEN / "e1_corridor.json")
    se = SumoEngine(sc, VehicleType.for_jam(150, 1.3), workdir=tmp_path)
    flows = ET.parse(tmp_path / "routes.rou.xml").getroot().findall("flow")
    total = sum(float(f.get("vehsPerHour")) / 60 for f in flows)
    expected = sum(rate.sum() * se.e.dt for _, _, rate in se.e.origins)
    assert total == pytest.approx(expected, rel=1e-6)


def test_short_run_conserves_vehicles(tmp_path):
    sc = _short("two_routes.json", "multipoint", veh_h=1200)
    se = SumoEngine(sc, VehicleType.for_jam(150, 1.3), horizon_s=40 * 60, workdir=tmp_path)
    r = se.run(0)
    entered = r.inflow["in"].sum()
    expected = sum(rate.sum() * se.e.dt for _, _, rate in se.e.origins)  # profile includes its last step, as in UNsim
    assert entered == pytest.approx(expected, abs=2)
    assert r.outflow["out"].sum() == pytest.approx(entered, abs=1)
    assert r.metrics["teleports"] == 0 and r.metrics["vehicles_left_at_horizon"] == 0
    # uncongested: time spent is close to free-flow time (6.0 km routes or less at 100 km/h)
    assert r.metrics["total_time_spent_veh_h"] < entered * 8.5 / 100 * 1.25


def test_meter_releases_at_its_rate(tmp_path):
    sc = spec.load(SCEN / "e1_corridor.json")
    for d in sc["demand"]:
        d["profile"] = {"minutes": [0, 30], "veh_h": [1000 if d["origin_node_id"] == "N0" else 700] * 2}
    se = SumoEngine(sc, VehicleType.for_jam(150, 1.3), horizon_s=40 * 60, workdir=tmp_path)
    r = se.run(0, meter_rates={"meter_1": 400.0})
    # 400 veh/h over the 30 min of demand, then the stored queue empties at the same rate
    released_rate = r.released["meter_1"] / (30 / 60)
    assert 0.85 * 400 <= released_rate <= 1.15 * 400 or r.released["meter_1"] == pytest.approx(400 * 40 / 60, rel=0.15)
    assert np.isfinite(r.metrics["total_time_spent_veh_h"])


def test_memory_effect_gives_a_capacity_drop(tmp_path):
    """E2b known answer: with the chosen memory setting (beta 1.4, tau 300 s,
    T0 1.29 s) the 3->2 lane drop discharges at least 5% below its highest
    flow before breakdown. About two minutes (TraCI)."""
    from experiments import e2b_sumo_drop as b

    cand = b.candidates("C")["C_b1.4_t300"]
    r = b._road_job(("C_b1.4_t300", cand, 3, 2, 1.29, 10, tmp_path))
    assert r["onset_min"] is not None and r["queued_share"] >= 0.8
    assert r["implied_drop"] >= 0.05
    assert r["collisions"] == 0 and r["teleports"] == 0


def test_lane_closure_never_cuts_a_connection():
    """A two-lane edge joining a one-lane edge from its left lane only: closing
    the left lane would cut the movement, so the right lane is closed."""
    pick = SumoEngine._lanes_to_close
    conns = [("in", "a1", 0, 0), ("in", "a1", 1, 1), ("a1", "b1", 1, 0)]
    assert pick("a1", 2, 1, "left", conns) == [0]
    assert pick("in", 2, 1, "left", conns) == [1]  # nothing cut: the preferred side
    assert pick("in", 2, 1, "right", conns) == [0]
    # a 3-lane edge with a left-hand exit from lane 2 and a straight-on edge
    conns = [("M", "N", k, k) for k in range(3)] + [("M", "F", 2, 0)]
    assert pick("M", 3, 1, "left", conns) == [0]
