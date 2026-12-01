"""Speed-limit levers in the UNsim engine: known answers derived by hand in
docs/speed-limits-unsim.md before any run."""

import numpy as np
import pytest

from ripple_lab import scenario as spec
from ripple_lab.engine_unsim import Engine

W = 2000 / (150 - 20)  # km/h, E1's road


def road(limit_lever=True, drop=0.1, minutes=90):
    """4 km at 3 lanes, a 3->2 lane drop, 2 km at 2 lanes; 4,500 veh/h."""
    sc = {
        "ripple_scenario": "0.1", "name": "lane drop with a speed-limit zone", "config": dict(spec.UNITS),
        "node": [{"node_id": n, "x_coord": x, "y_coord": 0} for n, x in (("O", 0), ("LD", 4), ("E", 6))],
        "link": [{"link_id": "U", "from_node_id": "O", "to_node_id": "LD", "directed": True,
                  "facility_type": "freeway", "length": 4.0, "lanes": 3, "free_speed": 100, "capacity": 2000,
                  "rpl_jam_density": 150},
                 {"link_id": "D", "from_node_id": "LD", "to_node_id": "E", "directed": True,
                  "facility_type": "freeway", "length": 2.0, "lanes": 2, "free_speed": 100, "capacity": 2000,
                  "rpl_jam_density": 150}],
        "demand": [{"origin_node_id": "O", "destination_node_id": "E",
                    "profile": {"minutes": [0, minutes], "veh_h": [4500, 4500]}}],
        "behaviour": {"model": "fixed_splits"},
        "physics": {"cell_length": 0.5, "capacity_drop": drop},
        "levers": [{"lever_id": "zone", "type": "speed_limit",
                    "area": [{"link_id": "U", "start_lr": 2500, "end_lr": 3500}],
                    "measure": [{"link_id": "D", "start_lr": 0, "end_lr": 500}]}] if limit_lever else [],
    }
    return spec.from_dict(sc)


def hold(v):
    return lambda obs: {"zone": v}


def test_capacity_under_a_limit():
    e = Engine(road())
    pc = e.piece_of["U#5"]
    assert e.wave_speed(pc) == pytest.approx(W)
    assert e.lane_capacity_at(pc, 60) == pytest.approx(60 * W * 150 / (60 + W))
    assert e.lane_capacity_at(pc, 60) == pytest.approx(1836.7, abs=0.1)
    assert e.lane_capacity_at(pc, 20) == pytest.approx(1304.3, abs=0.1)
    assert e.lane_capacity_at(pc, 100) == 2000 and e.lane_capacity_at(pc, 130) == 2000


def test_area_maps_to_pieces():
    e = Engine(road())
    assert e.speed_levers["zone"] == ["U#5", "U#6"]
    assert e.unsupported_levers == []


@pytest.mark.parametrize("drop", [None, "ltm"])
def test_limit_at_free_speed_changes_nothing(drop):
    base = Engine(road(limit_lever=False)).run(drop=drop)
    r = Engine(road()).run(controller=hold(100), drop=drop)
    assert np.allclose(r.dep, base.dep) and np.allclose(r.arr, base.arr)
    assert r.metrics["limit_delay_veh_h"] == 0.0


def _past_drop(run, t0=40, t1=80):
    return run.link_inflow_veh_h("D", t0, t1)


def test_without_control_the_lane_drop_breaks_down():
    r = Engine(road()).run(drop="ltm")
    assert _past_drop(r) == pytest.approx(0.9 * 4000, rel=0.005)


@pytest.mark.parametrize("drop", [None, "ltm"])
def test_mainstream_control_prevents_the_drop(drop):
    e = Engine(road())
    r = e.run(controller=hold(20), drop=drop)
    zone = 3 * 20 * W * 150 / (20 + W)  # 3,913 veh/h
    assert zone == pytest.approx(3913, abs=1)
    assert _past_drop(r) == pytest.approx(zone, rel=0.005)
    if drop == "ltm":
        # the lane drop and the links between zone and drop never run at a discharge rate
        downstream = [e.index[n] for n in ("U#7", "D#0")]
        assert not r.dropped[downstream].any()
    # the queue waits upstream of the zone, not in front of the lane drop
    k = 480  # minute 80
    assert r.occupancy[e.index["U#4"], k] / 0.5 / 3 > 20  # over critical density
    assert r.occupancy[e.index["U#7"], k] / 0.5 / 3 < 20  # under it


def test_untracked_delay_is_reported():
    e = Engine(road())
    r = e.run(controller=hold(20), drop="ltm")
    zone_in = r.arr[e.index["U#5"], -1]  # vehicles that entered the zone
    assert r.metrics["limit_delay_veh_h"] == pytest.approx(zone_in * 1.0 * (1 / 20 - 1 / 100), rel=1e-6)
    # about 156.5 veh-h per hour while the zone carries 3,913 veh/h
    assert 3913 * 1.0 * (1 / 20 - 1 / 100) == pytest.approx(156.5, abs=0.1)
