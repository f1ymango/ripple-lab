import numpy as np
import pytest

from ripple_lab.control import Alinea
from ripple_lab.corridor import (
    Corridor, Demand, Incident, OffRamp, OnRamp, Profile, simulate,
)


def flat(veh_h, minutes=60):
    return Profile((0.0, minutes), (veh_h, veh_h))


def simple(lanes=(3,) * 10, **kw):
    return Corridor(lanes=lanes, **kw)


def test_light_traffic_flows_at_free_speed():
    c = simple()
    r = simulate(c, Demand(flat(2000), ()))
    m = r.metrics
    # 2000 veh/h for 1 h over 5 km at 100 km/h: 2000 veh * 0.05 h = 100 veh-h,
    # up to discretisation of the first and last cells.
    assert m["total_time_spent_veh_h"] == pytest.approx(100, rel=0.06)
    assert m["congested_cell_minutes"] == 0


def test_vehicles_are_conserved():
    c = simple(on_ramps=(OnRamp(4),), off_ramps=(OffRamp(2, 0.2),))
    r = simulate(c, Demand(flat(5000), (flat(1200),)))
    m = r.metrics
    assert m["vehicles_left"] + m["vehicles_still_in_system"] == pytest.approx(
        m["vehicles_entered"], rel=1e-9)
    assert m["vehicles_still_in_system"] < 0.01


def test_bottleneck_discharges_at_dropped_capacity():
    # Three lanes drop to two; 5000 veh/h exceeds the 4000 veh/h bottleneck.
    c = simple(lanes=(3,) * 8 + (2,) * 4, capacity_drop=0.1)
    r = simulate(c, Demand(flat(5000), ()))
    steady = r.outflow[200:300, -1]  # well inside the congested period
    assert np.allclose(steady, 0.9 * 4000, rtol=0.02)


def test_without_capacity_drop_bottleneck_discharges_at_capacity():
    c = simple(lanes=(3,) * 8 + (2,) * 4, capacity_drop=0.0)
    r = simulate(c, Demand(flat(5000), ()))
    assert np.allclose(r.outflow[200:300, -1], 4000, rtol=0.02)


def test_incident_reduces_capacity_only_while_active():
    c = simple()
    inc = Incident(cell=6, start_s=600, end_s=1200, lanes_open=1)
    r = simulate(c, Demand(flat(4000), ()), incidents=(inc,))
    during = (r.t_s >= 600) & (r.t_s < 1200)
    assert (r.lanes_open[during, 6] == 1).all()
    assert (r.lanes_open[~during, 6] == 3).all()
    assert r.metrics["congested_cell_minutes"] > 0


def test_off_ramp_flow_is_blocked_by_downstream_queue():
    # FIFO diverge: when the mainline beyond the exit is jammed, exits fall too.
    c = simple(lanes=(3,) * 6 + (1,) * 4, off_ramps=(OffRamp(3, 0.3),), capacity_drop=0.0)
    r = simulate(c, Demand(flat(5000), ()))
    early, late = r.exit_flow[30, 3], r.exit_flow[300, 3]
    assert early == pytest.approx(0.3 * 5000, rel=0.05)
    # Queue reaches the diverge: mainline beyond it carries the 2000 veh/h
    # one-lane capacity, so FIFO lets 0.3 / 0.7 of that leave by the exit.
    assert late == pytest.approx(0.3 / 0.7 * 2000, rel=0.03)


def test_alinea_holds_merge_density_near_target():
    c = simple(lanes=(3,) * 10, on_ramps=(OnRamp(5, max_queue=1e9),), capacity_drop=0.1)
    ctrl = Alinea()
    r = simulate(c, Demand(flat(5000, 90), (flat(1500, 90),)), controller=ctrl)
    k_lane = r.density[180:500, 6] / 3
    target = ctrl.target_fraction * c.critical_lane_density
    assert abs(k_lane.mean() - target) < 0.1 * target


def test_queue_override_keeps_ramp_queue_bounded():
    # 5200 + 1200 veh/h exceeds the 6000 veh/h merge, so ALINEA meters the ramp.
    # Ramp demand stays below the ramp's guaranteed merge share (0.25 * 0.9 *
    # 6000 = 1350 veh/h); above that no controller could bound the queue.
    c = simple(lanes=(3,) * 10, on_ramps=(OnRamp(5, max_queue=50),))
    r = simulate(c, peak_demand(), controller=Alinea())
    assert r.metrics["max_ramp_queue_veh"][0] > 40  # metering did build a queue
    # One control period of overshoot is allowed: demand arrives between updates.
    assert r.ramp_queue.max() <= 50 + 1200 * 60 / 3600 + 1


def peak_demand():
    rise = (0.0, 30.0, 90.0, 120.0)
    return Demand(Profile(rise, (3000, 5200, 5200, 3000)), (Profile(rise, (400, 1200, 1200, 400)),))


def test_alinea_prevents_merge_breakdown_under_gradual_demand():
    c = simple(lanes=(3,) * 10, on_ramps=(OnRamp(5, max_queue=1e9),))
    free = simulate(c, peak_demand())
    metered = simulate(c, peak_demand(), controller=Alinea())
    upstream = slice(0, 5)
    jam = lambda r: (r.speed[:, upstream] < 50).sum()
    assert jam(free) > 0
    # Most breakdown is prevented; some remains while the integral term catches up.
    assert jam(metered) < 0.25 * jam(free)


def test_breakdown_guard_lets_alinea_recover_from_a_sudden_breakdown():
    c = simple(lanes=(3,) * 10, on_ramps=(OnRamp(5, max_queue=1e9),))
    sudden = Demand(flat(5200, 90), (flat(1200, 90),))
    blind = simulate(c, sudden, controller=Alinea(breakdown_guard=False))
    guarded = simulate(c, sudden, controller=Alinea())
    assert blind.metrics["max_ramp_queue_veh"][0] < 1  # never metered
    assert guarded.metrics["max_ramp_queue_veh"][0] > 40


def test_cfl_violation_is_rejected():
    with pytest.raises(ValueError, match="CFL"):
        simulate(simple(), Demand(flat(1000), ()), dt_s=30)


def test_ramp_validation():
    with pytest.raises(ValueError):
        Corridor(lanes=(3, 3), on_ramps=(OnRamp(0),))
    with pytest.raises(ValueError):
        Corridor(lanes=(3, 3), off_ramps=(OffRamp(1, 0.1),))


def test_speed_limit_capacity_follows_the_triangular_diagram():
    from ripple_lab.corridor import lane_capacity_at
    c = simple()
    assert lane_capacity_at(c, np.array(100.0)) == pytest.approx(2000)
    # 60 km/h: 60 * w * 150 / (60 + w) with w = 2000 / 130
    w = 2000 / 130
    assert lane_capacity_at(c, np.array(60.0)) == pytest.approx(60 * w * 150 / (60 + w))


def test_mainstream_control_holds_the_lane_drop_below_breakdown():
    from ripple_lab.control import MainstreamControl, SpeedLimitLoop
    c = simple(lanes=(3,) * 10 + (2,) * 2, capacity_drop=0.1)
    rise = (0.0, 30.0, 90.0, 120.0)
    d = Demand(Profile(rise, (3000, 4400, 4400, 3000)), ())
    free = simulate(c, d)
    ctrl = MainstreamControl((SpeedLimitLoop(area=(5, 6, 7), measure=(9, 10)),))
    held = simulate(c, d, speed_control=ctrl)
    assert held.speed_limit[:, 6].min() < 100  # limits were applied
    assert (held.speed_limit[:, 9] == 100).all()  # acceleration area stays unlimited
    # Discharge at the lane drop stays near full capacity instead of dropping.
    peak = slice(int(45 * 6), int(90 * 6))
    assert held.outflow[peak, 10].mean() > free.outflow[peak, 10].mean()
    assert held.metrics["total_time_spent_veh_h"] < free.metrics["total_time_spent_veh_h"]


def test_integer_ramp_capacity_does_not_truncate_metering_rates():
    # Regression: an int capacity made ALINEA's rate array int, truncating rates.
    d = Demand(Profile((0.0, 30.0, 90.0, 120.0), (3000, 5200, 5200, 3000)),
               (Profile((0.0, 30.0, 90.0, 120.0), (400, 1200, 1200, 400)),))
    as_float = simulate(simple(on_ramps=(OnRamp(5, capacity=1800.0),)), d, controller=Alinea())
    as_int = simulate(simple(on_ramps=(OnRamp(5, capacity=1800),)), d, controller=Alinea())
    assert as_int.metrics == as_float.metrics
