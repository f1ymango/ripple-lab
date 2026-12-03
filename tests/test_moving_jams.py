"""Moving jams: drop="moving", the inverted-lambda link model of van der Gun,
Pel and van Arem (2017) on UNsim. Known answers declared in
docs/moving-jams-plan.md, section 4 (M1-M11), before any code."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from ripple_lab import scenario as spec
from ripple_lab.engine_unsim import Engine
from ripple_lab.jam_scenarios import (K_C, K_D, K_J, K_S, Q_S, W_D, closure_chain, crossings, density,
                                      front_speed, head_speed, lane_drop_chain, merge_chain)

E1 = Path(__file__).resolve().parents[1] / "scenarios" / "e1_corridor.json"
DT = 10.0


def _e1(variant=None, drop=None):
    raw = json.loads(E1.read_text())
    if drop is not None:
        raw = copy.deepcopy(raw)
        raw["physics"]["capacity_drop"] = drop
    return spec.from_dict(raw, variant)


# ---------------------------------------------------------------- M1: zero drop
@pytest.mark.parametrize("variant", [None, "incident"])
def test_m1_zero_drop_is_unsim(variant):
    # with d = 0 the inverted lambda is UNsim's triangle (their Theorems 4 and 6)
    engine = Engine(_e1(variant, drop=0.0))
    ref, mov = engine.run(), engine.run(drop="moving")
    scale = float(np.abs(ref.arr).max())
    assert np.abs(mov.arr - ref.arr).max() <= 1e-9 * scale
    assert np.abs(mov.dep - ref.dep).max() <= 1e-9 * scale


@pytest.mark.parametrize("name, variant", [("two_routes.json", None), ("braess_dynamic.json", "bridge")])
def test_m1_zero_drop_is_unsim_duo(name, variant):
    # route choice: against UNsim's own JAX DUO model
    sc = copy.deepcopy(spec.load(E1.parent / name, variant))
    sc.setdefault("physics", {})["capacity_drop"] = 0.0
    spec.validate(sc)
    engine = Engine(sc)
    ref, mov = engine.simulate_jax(), engine.run(drop="moving")
    scale = float(np.abs(ref.arr).max())
    assert np.abs(mov.arr - ref.arr).max() <= 1e-9 * scale
    assert np.abs(mov.dep - ref.dep).max() <= 1e-9 * scale


# ---------------------------------------------------------------- M2: lane drop
def test_m2_standing_queue_at_a_lane_drop_discharges_q_d():
    engine = Engine(lane_drop_chain(), DT, horizon_s=5400.0)
    runs = {d: engine.run(drop=d) for d in ("ltm", "moving")}
    out = {d: r.link_outflow_veh_h("B", 30, 60) for d, r in runs.items()}
    assert out["moving"] == pytest.approx((1 - 0.1) * 2 * 2000, rel=0.01)
    assert out["moving"] == pytest.approx(out["ltm"], rel=0.01)


# ---------------------------------------------------------------- M8: conservation
def _check_conservation(engine, run):
    W = engine.world()
    arr, dep = run.arr, run.dep
    for nd in W.NODES:
        ins = [l.id for l in nd.inlinks.values()]
        outs = [l.id for l in nd.outlinks.values()]
        if ins and outs:
            scale = max(float(dep[ins].max()), 1.0)
            assert np.abs(dep[ins].sum(axis=0) - arr[outs].sum(axis=0)).max() <= 1e-9 * scale, nd.name
    occ = arr - dep
    assert occ.min() >= -1e-9
    assert np.diff(arr, axis=1).min() >= -1e-9 and np.diff(dep, axis=1).min() >= -1e-9
    total = sum(float(r.sum()) * engine.dt for _, _, r in engine.origins)
    entered = sum(float(arr[l.id, -1]) for nd in W.NODES if not nd.inlinks for l in nd.outlinks.values())
    assert entered + run.final_queue == pytest.approx(total, rel=1e-9)


@pytest.mark.parametrize("case", ["jam_at_q_d", "jam_at_capacity", "lane_drop", "e1_incident"])
def test_m8_conservation(case):
    if case == "jam_at_q_d":
        engine = Engine(closure_chain(1800.0), DT, horizon_s=3600.0)
    elif case == "jam_at_capacity":
        engine = Engine(closure_chain(2000.0), DT, horizon_s=3600.0)
    elif case == "lane_drop":
        engine = Engine(lane_drop_chain(), DT, horizon_s=5400.0)
    else:
        engine = Engine(_e1("incident"))
    _check_conservation(engine, engine.run(drop="moving"))


# ---------------------------------------------------------------- M3-M7: a jam from a closure
# E1's freeway class: q_D = 1,800 veh/h/lane at k_D = 18; w_D = 1,800 / 132;
# coasting state (40, 1,500). The last piece is closed from minute 10 to 15.


def _jam_run(inflow_lane, dt=DT, cell=0.5):
    engine = Engine(closure_chain(inflow_lane, cell_km=cell), dt, horizon_s=3600.0)
    return engine, engine.run(drop="moving")


def _head_speed(engine, run, dt=DT):
    return head_speed(engine, run, dt)


@pytest.fixture(scope="module")
def jam_at_q_d():
    return _jam_run(1800.0)


def test_m3_jam_head_moves_upstream_at_w_d(jam_at_q_d):
    assert _head_speed(*jam_at_q_d) == pytest.approx(-W_D, rel=0.05)


def test_m4_jam_head_discharges_q_d(jam_at_q_d):
    _, run = jam_at_q_d
    assert run.link_outflow_veh_h("A", 20, 50) == pytest.approx(3 * 1800.0, rel=0.01)


def test_m5_jam_at_inflow_q_d_keeps_its_size(jam_at_q_d):
    engine, run = jam_at_q_d
    k, _ = density(engine, run)
    excess = np.where(k > K_C, (k - K_D) * 0.5 * 3, 0.0).sum(axis=0)  # vehicles in the jam above k_D
    window = excess[int(20 * 6):int(40 * 6) + 1]
    assert np.abs(window / window[0] - 1).max() <= 0.02


def test_m6_jam_below_q_d_dissolves_from_its_tail():
    engine, run = _jam_run(1200.0)
    k, _ = density(engine, run)
    # theory: during the closure the tail shock from (12, 1,200) into the jam
    # (k_J, 0) builds a jam of length 5 min x |s|; after the reopening the head
    # moves at -w_D and catches the tail
    s = 1200.0 / (K_J - 12.0)
    lifetime_min = s * 5.0 / (W_D - s)
    open_step = int(15 * 60 / DT)
    jammed = (k > K_C).any(axis=0)
    gone = open_step + int(np.argmax(~jammed[open_step:]))
    assert (gone - open_step) * DT / 60 == pytest.approx(lifetime_min, rel=0.10)


def test_m7_jam_above_q_d_grows_by_the_coasting_state():
    engine, run = _jam_run(2000.0)
    k, centres = density(engine, run)
    tail = crossings(k, (K_C + K_S) / 2, int(10 * 60 / DT), down=False)
    shock = (2000.0 - Q_S) / (K_C - K_S)  # -25 km/h
    assert front_speed(tail, centres, DT, 1.0, 8.0) == pytest.approx(shock, rel=0.10)


@pytest.mark.parametrize("inflow", [2000.0, 1900.0])
@pytest.mark.parametrize("k_s", [30.0, 40.0, 60.0])
def test_f1_growing_jam_tail_at_shock_speed(inflow, k_s):
    # plan section 9: the fractional T removes the one-step-per-piece lead
    sc = closure_chain(inflow)
    sc["physics"]["coasting_density"] = (k_s - K_C) / (K_J - K_C)
    engine = Engine(sc, DT, horizon_s=3600.0)
    k, centres = density(engine, engine.run(drop="moving"))
    k_in = inflow / 100.0  # free branch at 100 km/h
    q_s = W_D * (K_J - k_s)
    shock = (inflow - q_s) / (k_in - k_s)
    tail = crossings(k, (k_in + k_s) / 2, int(10 * 60 / DT), down=False)
    assert front_speed(tail, centres, DT, 1.0, 8.0) == pytest.approx(shock, rel=0.03)


def test_m9_discretisation(jam_at_q_d):
    base_engine, base = jam_at_q_d
    ref_speed, ref_tts = _head_speed(base_engine, base), base.metrics["total_time_spent_veh_h"]
    for dt, cell in ((5.0, 0.5), (5.0, 0.25)):
        engine, run = _jam_run(1800.0, dt, cell)
        assert _head_speed(engine, run, dt) == pytest.approx(ref_speed, rel=0.02), (dt, cell)
        assert run.metrics["total_time_spent_veh_h"] == pytest.approx(ref_tts, rel=0.02), (dt, cell)


# ---------------------------------------------------------------- M10: detachment at a merge
def test_m10_queue_head_detaches_from_the_merge_when_the_ramp_stops():
    engine = Engine(merge_chain(), DT, horizon_s=3600.0)
    run = engine.run(drop="moving")
    ramp = engine.index[engine.pieces["R"][-1].name]
    last_a = engine.index[engine.pieces["A"][-1].name]
    ramp_out = np.diff(run.dep[ramp]) / DT * 3600
    a_out = np.diff(run.dep[last_a]) / DT * 3600
    last_ramp = int(np.nonzero(ramp_out > 1e-6)[0].max())  # last step the ramp feeds the merge
    assert a_out[last_ramp - 5:last_ramp].max() < 0.95 * 3 * 1800.0  # a queue stood at the merge
    assert a_out[last_ramp + 1] == pytest.approx(3 * 1800.0, rel=0.01)  # the head leaves at once ...
    k, centres = density(engine, run)
    level = (K_D + float(k[-1, last_ramp])) / 2  # between the queue and the discharge state
    head = crossings(k, level, last_ramp)
    assert front_speed(head, centres, DT, 1.0, 5.0) == pytest.approx(-W_D, rel=0.05)  # ... and moves at -w_D


# ---------------------------------------------------------------- M11: gradients
@pytest.fixture(scope="module")
def metered_merge():
    engine = Engine(merge_chain(), DT, horizon_s=3600.0)
    return engine, engine.jax("fraction", 60.0, drop=True, moving=True)


def test_m11_jax_loss_is_the_stepped_run(metered_merge):
    # not a declared answer: the jitted scan and the chunked run are one model
    engine, frac = metered_merge
    run = engine.run(drop="moving")
    expected = run.metrics["total_time_spent_veh_h"] + run.metrics["vehicles_left_at_horizon"]
    assert float(frac.loss(frac.no_metering())) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("level", [0.9, 0.7, 0.5])
def test_m11_gradients_through_a_moving_jam(metered_merge, level):
    _, frac = metered_merge
    x = frac.no_metering() * level
    _, g = frac.loss_and_grad(x)
    g = np.array(g)
    assert np.isfinite(g).all() and np.abs(g).max() > 0
    d = np.random.default_rng(0).normal(size=g.shape)
    eps = 1e-4
    fd = (float(frac.loss(x + eps * d)) - float(frac.loss(x - eps * d))) / (2 * eps)
    assert float((g * d).sum()) == pytest.approx(fd, rel=0.05)
