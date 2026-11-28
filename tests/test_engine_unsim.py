"""UNsim engine adapter: scenario conversion, agreement with the corridor CTM,
JAX/Python consistency, and meter gradients."""

import copy
from dataclasses import replace

import numpy as np
import pytest

from ripple_lab import scenario as spec
from ripple_lab.control import Alinea
from ripple_lab.corridor import simulate
from ripple_lab.engine_unsim import CorridorBridge, Engine, optimise_cma, refine
from ripple_lab.scenario import ScenarioError

UNITS = dict(spec.UNITS)
PEAK = {"minutes": [0, 10, 40, 60], "veh_h": [3000, 4200, 4200, 2000]}
RAMP = {"minutes": [0, 10, 40, 60], "veh_h": [400, 700, 700, 300]}


def _road(link_id, a, b, km, lanes):
    return {"link_id": link_id, "from_node_id": a, "to_node_id": b, "directed": True, "facility_type": "freeway",
            "length": km, "lanes": lanes, "free_speed": 100, "capacity": 2000, "rpl_jam_density": 150}


def _ramp(link_id, a, b, kind, capacity):
    return {"link_id": link_id, "from_node_id": a, "to_node_id": b, "directed": True, "facility_type": kind,
            "length": 0.3, "lanes": 1, "free_speed": 60, "capacity": capacity}


SMALL = {
    "ripple_scenario": "0.1", "name": "small corridor", "config": UNITS,
    "node": [{"node_id": n, "x_coord": x, "y_coord": y} for n, x, y in
             (("N0", 0, 0), ("X", 1.5, 0), ("J", 2, 0), ("LD", 4, 0), ("E", 5, 0), ("XF", 1.8, 0.4), ("O", 1.7, -0.4))],
    "link": [_road("M1", "N0", "X", 1.5, 3), _road("M2", "X", "J", 0.5, 3), _road("M3", "J", "LD", 2.0, 3),
             _road("M4", "LD", "E", 1.0, 2), _ramp("F", "X", "XF", "off_ramp", 1500),
             _ramp("R", "O", "J", "on_ramp", 1800)],
    "demand": [{"origin_node_id": "N0", "destination_node_id": None, "profile": PEAK},
               {"origin_node_id": "O", "destination_node_id": None, "profile": RAMP}],
    "behaviour": {"model": "fixed_splits", "splits": [{"from_link_id": "M1", "to_link_id": "F", "share": 0.1}]},
    "levers": [{"lever_id": "meter", "type": "ramp_meter", "link_id": "R"}],
    "physics": {"cell_length": 0.5, "capacity_drop": 0.1, "merge_priority": 0.75},
    "variants": {"incident": {"events": [{"event_id": "crash", "type": "lane_closure", "link_id": "M3",
                                          "start_lr": 1000, "end_lr": 1500, "lanes_open": 1,
                                          "start_min": 15, "end_min": 30}]}},
}


def _load(variant=None, raw=SMALL):
    return spec.from_dict(raw, variant)


def _ctm(sc, controller=None):
    cs = spec.to_corridor(sc)
    corridor = replace(cs.corridor, capacity_drop=0.0)
    return simulate(corridor, cs.demand, controller, cs.incidents, **cs.simulate_kwargs)


def _tts(x):
    return x.metrics["total_time_spent_veh_h"]


@pytest.mark.parametrize("variant", [None, "incident"])
def test_matches_corridor_ctm_without_capacity_drop(variant):
    sc = _load(variant)
    engine = Engine(sc)
    run = engine.run()
    assert run.metrics["vehicles_left_at_horizon"] == pytest.approx(0.0, abs=1e-6)
    assert _tts(run) == pytest.approx(_tts(_ctm(sc)), rel=0.02)
    # the corridor view of the run reports the same time spent
    assert _tts(CorridorBridge(engine, spec.to_corridor(sc)).result(run)) == pytest.approx(_tts(run), rel=1e-9)


def test_pieces_follow_cell_length_and_ramps_are_points():
    engine = Engine(_load())
    assert [p.name for p in engine.pieces["M1"]] == ["M1#0", "M1#1", "M1#2"]
    assert engine.pieces["R"][0].length_km == pytest.approx(60 / 3.6 * 10 / 1000)
    assert engine.pieces["M2"][0].name == "M2"  # one piece keeps the link's name
    assert engine.diverge["X"] == {"F": 0.1, "M2": pytest.approx(0.9)}
    assert engine.closures == []
    assert Engine(_load("incident")).closures == [("M3#2", 900.0, 1800.0, 1)]


def test_alinea_in_the_loop_matches_ctm():
    sc = _load("incident")
    cs = spec.to_corridor(sc)
    engine = Engine(sc)
    run = engine.run(CorridorBridge(engine, cs).controller(Alinea()))
    assert _tts(run) == pytest.approx(_tts(_ctm(sc, Alinea())), rel=0.02)
    assert run.meter_rate.min() < 1800  # the meter acted


def test_jax_matches_python_and_fraction_one_is_no_metering():
    engine = Engine(_load("incident"))
    python = _tts(engine.run())
    rate, frac = engine.jax("rate"), engine.jax("fraction")
    assert float(rate.loss(rate.no_metering())) == pytest.approx(python, rel=1e-9)
    assert float(frac.loss(frac.no_metering())) == pytest.approx(python, rel=1e-9)


def test_meter_gradients_rate_is_flat_fraction_is_not():
    engine = Engine(_load("incident"))
    rate, frac = engine.jax("rate"), engine.jax("fraction")
    _, g_rate = rate.loss_and_grad(rate.no_metering() * 0.99)
    _, g_frac = frac.loss_and_grad(frac.no_metering() * 0.99)
    assert float(np.abs(np.array(g_rate)).max()) == 0.0  # a non-binding cap gives no signal
    assert float(np.abs(np.array(g_frac)).max()) > 0.0


def test_fraction_gradient_matches_finite_difference():
    frac = Engine(_load("incident")).jax("fraction")
    x = frac.no_metering() * 0.6
    _, g = frac.loss_and_grad(x)
    g = np.array(g)
    j, k = np.unravel_index(np.argmax(np.abs(g)), g.shape)
    e = np.zeros(g.shape)
    e[j, k] = 1e-4
    fd = (float(frac.loss(x + e)) - float(frac.loss(x - e))) / 2e-4
    assert g[j, k] == pytest.approx(fd, rel=1e-3)


def test_ctm_drop_rule_adds_delay():
    engine = Engine(_load())
    assert _tts(engine.run(drop="ctm")) > _tts(engine.run())


def _no_drop(raw=SMALL):
    raw = copy.deepcopy(raw)
    raw["physics"]["capacity_drop"] = 0.0
    return raw


@pytest.mark.parametrize("variant", [None, "incident"])
def test_ltm_drop_of_zero_is_unsim(variant):
    # the JAX step with its drop logic, run in chunks with ALINEA in the loop,
    # equals UNsim's own Python model when the drop is zero
    sc = _load(variant, _no_drop())
    engine = Engine(sc)
    cs = spec.to_corridor(sc)
    assert _tts(engine.run(drop="ltm")) == pytest.approx(_tts(engine.run()), rel=1e-9)
    with_alinea = [_tts(engine.run(CorridorBridge(engine, cs).controller(Alinea()), drop=d)) for d in (None, "ltm")]
    assert with_alinea[0] == pytest.approx(with_alinea[1], rel=1e-9)


def test_ltm_drop_breaks_down_at_the_bottleneck_without_a_ghost_queue():
    engine = Engine(_load())
    run = engine.run(drop="ltm")
    assert _tts(run) > _tts(engine.run()) * 1.01  # the drop costs time
    feeding = engine.index["M3#3"]  # last piece before the lane drop
    assert run.dropped[feeding].any() and not run.dropped[feeding, -1]  # onset, then release
    after = engine.index["M4#0"]  # first piece after the lane drop stays in free flow
    density = run.occupancy[after] / 0.5 / 2
    assert density.max() <= 2000 / 100 + 1e-6
    # the bottleneck discharges at (1 - drop) of its capacity while the queue stands
    flow = np.diff(run.arr[after]) / engine.dt * 3600
    assert flow[run.dropped[feeding]].max() == pytest.approx(0.9 * 4000, rel=1e-6)


def test_ltm_drop_does_not_depend_on_cell_size():
    delays = []
    for cell in (0.5, 0.25):
        raw = copy.deepcopy(SMALL)
        raw["physics"]["cell_length"] = cell
        engine = Engine(_load(raw=raw), dt_s=4.0)
        delays.append(_tts(engine.run(drop="ltm")) - _tts(engine.free_flow().run()))
    assert delays[0] == pytest.approx(delays[1], rel=0.005)


def test_ltm_drop_jax_model_matches_stepped_run_and_has_gradients():
    engine = Engine(_load("incident"))
    stepped = _tts(engine.run(drop="ltm"))
    frac = engine.jax("fraction", drop=True)
    assert float(frac.loss(frac.no_metering())) == pytest.approx(stepped, rel=1e-9)
    _, g = frac.loss_and_grad(frac.no_metering() * 0.99)
    g = np.array(g)
    assert np.isfinite(g).all() and np.abs(g).max() > 0


def test_held_flow_is_zero_in_free_flow_and_counts_congestion():
    engine = Engine(_load())
    frac = engine.jax("fraction", drop=True)
    _, _, held = frac.simulate(frac.no_metering())
    assert float(np.array(held).sum()) > 0
    free = engine.free_flow().jax("fraction", drop=True)
    _, _, held = free.simulate(free.no_metering())
    assert float(np.array(held).sum()) == pytest.approx(0.0, abs=1e-6)
    x = frac.no_metering() * 0.8
    (pen, loss), _ = frac.penalised_and_grad(x, 0.0)
    assert float(pen) == pytest.approx(float(loss)) == pytest.approx(float(frac.loss(x)))


def test_refine_repeats_coarse_periods():
    engine = Engine(_load())
    fine = engine.jax("fraction", 60.0)
    plan = np.linspace(0.0, 1.0, fine.periods // 10)[None, :]  # one value per 10 minutes
    out = np.array(refine(plan, 600.0, fine))
    assert out.shape == (1, fine.periods)
    assert (out[0, :10] == plan[0, 0]).all() and out[0, 10] == plan[0, 1] and out[0, -1] == plan[0, -1]


def test_cma_improves_on_no_metering_and_batch_matches_single():
    engine = Engine(_load())
    coarse = engine.jax("fraction", 600.0, drop=True)
    xs = np.stack([np.array(coarse.no_metering()), np.array(coarse.no_metering()) * 0.5])
    batch = np.array(coarse.batch_loss(coarse.jnp.asarray(xs)))
    assert batch[1] == pytest.approx(float(coarse.loss(coarse.jnp.asarray(xs[1]))), rel=1e-12)
    plan, best, history, _ = optimise_cma(coarse, evaluations=320, popsize=16)
    assert best < float(coarse.loss(coarse.no_metering()))
    assert plan.shape == tuple(coarse.no_metering().shape) and 0 <= plan.min() and plan.max() <= 1
    assert history == sorted(history, reverse=True)  # best so far never gets worse


def test_drop_must_be_known():
    with pytest.raises(ValueError):
        Engine(_load()).run(drop="cmt")


def test_free_flow_is_below_congested():
    engine = Engine(_load())
    assert _tts(engine.free_flow().run()) < _tts(engine.run())


def test_rejects_what_it_cannot_represent():
    raw = copy.deepcopy(SMALL)
    raw["behaviour"]["splits"] = []
    with pytest.raises(ScenarioError, match="split shares"):
        Engine(_load(raw=raw))
    raw = copy.deepcopy(SMALL)
    raw["variants"]["incident"]["events"][0]["end_lr"] = 1200
    with pytest.raises(ScenarioError, match="align"):
        Engine(_load("incident", raw))
    raw = copy.deepcopy(SMALL)
    raw["behaviour"] = {"model": "user_equilibrium"}
    with pytest.raises(ScenarioError, match="fixed_splits"):
        Engine(_load(raw=raw))
