"""Closed-loop metering on the UNsim engine: demand noise, horizon prediction,
plan tracking and receding-horizon control."""

import numpy as np
import pytest

from ripple_lab.closed_loop import PlanSchedule, PlanTracking, RecedingHorizon, demand_factors
from ripple_lab.engine_unsim import Engine
from tests.test_engine_unsim import _load, _tts


def _plan_parts(engine, plan):
    fine = engine.jax("fraction", 60.0, drop=True)
    released = fine.released(plan)
    rates = {lv: released[j] for j, lv in enumerate(engine.meters)}
    return fine, rates


def test_demand_factors_are_reproducible_and_scale_demand():
    engine = Engine(_load())
    f1 = demand_factors(engine, np.random.default_rng(3))
    f2 = demand_factors(engine, np.random.default_rng(3))
    assert f1.shape == (len(engine.origins), engine.tsize) and (f1 > 0).all()
    assert np.array_equal(f1, f2)
    more = engine.with_demand(np.full_like(f1, 1.1))
    assert _tts(more.run(drop="ltm")) > _tts(engine.run(drop="ltm"))
    assert np.allclose(more.origins[0][2], 1.1 * engine.origins[0][2])
    with pytest.raises(ValueError):
        engine.with_demand(f1[:, :-1])


def test_horizon_from_the_start_is_the_loss_without_the_end_charge():
    frac = Engine(_load("incident")).jax("fraction", 60.0, drop=True)
    x = frac.no_metering() * 0.7
    single, batch = frac.horizon(frac.config.tsize)
    carry, dropped = frac.init_carry(), frac.jnp.zeros(frac.config.n_links, bool)
    spent, released = single(x, carry, dropped, 0)
    assert float(spent) == pytest.approx(float(frac._loss(x, 0.0)), rel=1e-10)
    assert released.shape == (len(frac.meter_caps), frac.config.tsize)
    both = np.array(batch(frac.jnp.stack([x, x * 0.5]), carry, dropped, 0))
    assert both[0] == pytest.approx(float(spent), rel=1e-12)


def test_plan_as_rates_replays_the_plan_and_zero_gain_tracking_is_open_loop():
    engine = Engine(_load())
    fine, rates = _plan_parts(engine, np.full((1, 180), 0.7))
    in_model = float(fine._loss(fine.jnp.full((1, 180), 0.7), 0.0))
    open_loop = _tts(engine.run(PlanSchedule(rates), drop="ltm"))
    assert open_loop == pytest.approx(in_model, rel=0.02)
    name = next(iter(engine.meters))
    still = PlanTracking(rates, {name: np.zeros(180)}, {name: ["M4#0"]}, {name: 1800.0}, gain=0.0)
    assert _tts(engine.run(still, drop="ltm")) == pytest.approx(open_loop, rel=1e-12)


def test_receding_horizon_uses_the_state_and_beats_no_control():
    engine = Engine(_load())
    mpc = RecedingHorizon(engine.jax("fraction", 600.0, drop=True), horizon_s=3600.0, every_s=1200.0,
                          evaluations=64, popsize=8)
    run = engine.run(mpc, drop="ltm")
    assert len(mpc.predicted) == int(np.ceil(engine.tsize * engine.dt / 1200.0))
    assert _tts(run) < _tts(engine.run(drop="ltm"))
    with pytest.raises(ValueError, match="state"):
        engine.run(RecedingHorizon(engine.jax("fraction", 600.0, drop=True), evaluations=16, popsize=8))


def _with_storage(vehicles):
    import copy

    from tests.test_engine_unsim import SMALL

    raw = copy.deepcopy(SMALL)
    for link in raw["link"]:
        if link["facility_type"] == "on_ramp":
            link["rpl_storage"] = vehicles
    return raw


def _ramp_queue(engine, run):
    lever, name = next(iter(engine.meters.items()))
    row = [o for o, _, _ in engine.origins].index(engine.ramp_origin_of[lever])
    return run.origin_queue[row] + run.waiting[engine.index[name]]


def test_storage_guardrail_keeps_ramp_queues_within_storage():
    engine = Engine(_load(raw=_with_storage(40)))
    assert engine.meter_storage == {"meter": 40.0}
    shut = PlanSchedule({"meter": np.zeros(180)})
    free = _ramp_queue(engine, engine.run(shut, drop="ltm"))
    held = _ramp_queue(engine, engine.run(shut, drop="ltm", storage=True))
    assert free.max() > 100  # a shut meter stores the whole ramp demand
    assert held.max() <= 40 + 1e-6
    assert held.max() > 30  # and the meter still uses the storage
    # fraction plans get the same floor, and the guardrail is inactive when not needed
    frac = engine.jax("fraction", 60.0, drop=True, storage=True)
    s = frac.counts(frac.jnp.zeros((1, frac.periods)))
    i = engine.index[engine.meters["meter"]]
    assert float(np.array(s.cum_departure)[i, -1]) > 0
    plain = engine.jax("fraction", 60.0, drop=True)
    x = plain.no_metering()
    assert float(frac.loss(x)) == pytest.approx(float(plain.loss(x)), rel=1e-12)
    with pytest.raises(ValueError, match="storage"):
        engine.run(storage=True)


def test_storage_guardrail_gives_finite_gradients():
    frac = Engine(_load(raw=_with_storage(40))).jax("fraction", 60.0, drop=True, storage=True)
    _, g = frac.loss_and_grad(frac.no_metering() * 0.5)
    g = np.array(g)
    assert np.isfinite(g).all() and np.abs(g).max() > 0
