import pytest

from ripple_lab.control import Alinea
from ripple_lab.corridor import Corridor, Demand, Incident, OffRamp, OnRamp, Profile, simulate
from ripple_lab.lp_bound import lower_bound


def flat(veh_h, minutes=30):
    return Profile((0.0, minutes), (veh_h, veh_h))


SMALL = Corridor(lanes=(3,) * 6 + (2,) * 2, on_ramps=(OnRamp(3, max_queue=40),),
                 off_ramps=(OffRamp(1, 0.1),), capacity_drop=0.1)
PEAK = Demand(flat(4300), (flat(600),))


def test_uncongested_bound_equals_simulation():
    c = Corridor(lanes=(3,) * 6, on_ramps=(OnRamp(3),))
    d = Demand(flat(2000), (flat(300),))
    sim = simulate(c, d)
    bound = lower_bound(c, d, horizon_s=2 * 3600)
    # Free flow: nothing to optimise, so the LP reproduces the simulation.
    assert bound.total_time_spent_veh_h == pytest.approx(
        sim.metrics["total_time_spent_veh_h"], rel=1e-4)


@pytest.mark.parametrize("controller", [None, Alinea()])
@pytest.mark.parametrize("incidents", [(), (Incident(4, 300, 900, 1),)])
def test_bound_is_below_every_simulated_controller(controller, incidents):
    sim = simulate(SMALL, PEAK, controller, incidents)
    bound = lower_bound(SMALL, PEAK, incidents, horizon_s=3 * 3600)
    assert bound.vehicles_at_horizon < 0.01
    assert bound.total_time_spent_veh_h <= sim.metrics["total_time_spent_veh_h"] * (1 + 1e-6)


def test_bound_matches_no_drop_free_run_or_better():
    no_drop = Corridor(**{**SMALL.__dict__, "capacity_drop": 0.0})
    sim = simulate(no_drop, PEAK)
    bound = lower_bound(SMALL, PEAK, horizon_s=3 * 3600)
    assert bound.total_time_spent_veh_h <= sim.metrics["total_time_spent_veh_h"] * (1 + 1e-6)


def test_ramp_storage_makes_the_bound_weaker_or_equal():
    free = lower_bound(SMALL, PEAK, horizon_s=3 * 3600)
    capped = lower_bound(SMALL, PEAK, horizon_s=3 * 3600, ramp_storage=True)
    assert capped.total_time_spent_veh_h >= free.total_time_spent_veh_h - 1e-6
    assert capped.ramp_queue.max() <= 40 + 1e-6
