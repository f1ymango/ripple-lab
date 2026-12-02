"""Closure capacity from the FHWA work-zone table (docs/ripple-map-v1-1.md)."""

import numpy as np
import pytest

from experiments import e2_engine_agreement as e2
from ripple_lab import ripple_dynamic as rd
from ripple_lab.engine_unsim import Engine
from ripple_lab.scenario import ScenarioError


def e1(option=True):
    sc = e2.load("e1_corridor.json")
    if option:
        sc["physics"]["closure_capacity"] = "fhwa_long_term"
    return sc


def discharge(run, link, minutes):
    """Mean outflow (veh/h) of the link's last piece over the given minutes."""
    e = run.engine
    q = np.diff(run.dep[e.index[e.pieces[link][-1].name]]) / e.dt * 3600
    per_min = int(round(60 / e.dt))
    return float(np.mean([q[m * per_min:(m + 1) * per_min].mean() for m in minutes]))


@pytest.mark.parametrize("drop", ["ltm", None])
def test_two_to_one_discharges_1400(drop):
    """Known answer 1: E1 M8 closed to one lane from minute 30 discharges
    1,400 veh/h, with the drop (capacity 1,400 / 0.9) and without it."""
    r = Engine(rd.perturb(e1(), ("lane-1@30", "M8"))).run(drop=drop)
    assert discharge(r, "M8", range(60, 120)) == pytest.approx(1400, rel=0.01)


def test_three_to_two_discharges_2900_and_now_matters():
    """Known answer 2: one lane closed on M6 (3 -> 2) discharges 2 x 1,450;
    the baseline's peak flow there is higher, so the lever costs time."""
    base = Engine(e1()).run(drop="ltm")
    r = Engine(rd.perturb(e1(), ("lane-1", "M6"))).run(drop="ltm")
    assert discharge(r, "M6", range(60, 120)) == pytest.approx(2900, rel=0.01)
    assert r.metrics["total_time_spent_veh_h"] - base.metrics["total_time_spent_veh_h"] > rd.FOOT_ABS


@pytest.mark.parametrize("drop", ["ltm", None])
def test_option_changes_nothing_without_closures(drop):
    """Known answer 3: no closure, no change."""
    a = Engine(e1(False)).run(drop=drop).metrics["total_time_spent_veh_h"]
    b = Engine(e1(True)).run(drop=drop).metrics["total_time_spent_veh_h"]
    assert a == b


def test_option_off_keeps_the_lane_capacity():
    sc = rd.perturb(e1(False), ("lane-1@30", "M8"))
    r = Engine(sc).run(drop="ltm")
    assert discharge(r, "M8", range(60, 120)) == pytest.approx(2000 * 0.9, rel=0.01)


def test_unknown_option_and_lane_counts_refused():
    sc = e1()
    sc["physics"]["closure_capacity"] = "hcm7"
    with pytest.raises(ScenarioError):
        Engine(sc)
    e = Engine(e1())
    pc = e.pieces["M8"][0]
    pc5 = type(pc)(**{**pc.__dict__, "lanes": 5}) if hasattr(pc, "__dict__") else None
    if pc5 is not None:
        with pytest.raises(ScenarioError):
            e.closed_lane_capacity(pc5, 3, False)
