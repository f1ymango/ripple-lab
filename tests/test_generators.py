"""Scenario generators: declared tests S1-S6 and S9
(docs/scenario-generators-plan.md, section 3). S5 runs on two grids here;
the experiment (experiments/scenario_generators.py) runs it on twenty."""

import json
from pathlib import Path

import numpy as np
import pytest

from ripple_lab import generators as g
from ripple_lab import scenario as spec
from ripple_lab.engine_unsim import Engine
from ripple_lab.signals import FixedTime, static_link_flows, webster_plan

E1 = Path(__file__).resolve().parents[1] / "scenarios" / "e1_corridor.json"


def _text(sc):
    return json.dumps(sc, sort_keys=True)


def run_grid(sc):
    """One 60-minute run under drop="moving" at the grid's step; signal grids
    under a Webster fixed-time plan for the peak."""
    dt = g.step_s(sc)
    engine = Engine(sc, dt, horizon_s=3600.0)
    if sc["behaviour"]["model"] == "fixed_splits":
        plan = webster_plan(engine, static_link_flows(engine, 10, 30), g.CYCLE_S)
        return engine, engine.run(FixedTime(engine, plan), control_period_s=dt, drop="moving")
    return engine, engine.run(drop="moving")


def check_conservation(engine, run):
    """As M8 (tests/test_moving_jams.py): every node and step, nothing
    negative, entered plus waiting equals demand."""
    W = engine.world()
    arr, dep = run.arr, run.dep
    scale = max(float(np.abs(arr).max()), 1.0)
    for nd in W.NODES:
        ins = [l.id for l in nd.inlinks.values()]
        outs = [l.id for l in nd.outlinks.values()]
        if ins and outs:
            assert np.abs(dep[ins].sum(axis=0) - arr[outs].sum(axis=0)).max() <= 1e-9 * scale, nd.name
    assert (arr - dep).min() >= -1e-9 * scale
    assert np.diff(arr, axis=1).min() >= -1e-9 and np.diff(dep, axis=1).min() >= -1e-9
    total = sum(float(r.sum()) * engine.dt for _, _, r in engine.origins)
    entered = sum(float(arr[l.id, -1]) for nd in W.NODES if not nd.inlinks for l in nd.outlinks.values())
    assert entered + run.final_queue == pytest.approx(total, rel=1e-9)


# ---------------------------------------------------------------- S1: determinism
def test_s1_same_seed_same_scenario():
    for seed in (0, 7):
        assert _text(g.grid(seed)) == _text(g.grid(seed))


def test_s1_ten_seeds_ten_networks():
    nets = {_text({k: g.grid(s)[k] for k in ("node", "link")}) for s in range(10)}
    assert len(nets) == 10


# ---------------------------------------------------------------- S2: validity
@pytest.mark.parametrize("seed", range(6))
def test_s2_valid_and_within_both_step_rules(seed):
    sc = g.grid(seed)
    spec.validate(sc)
    dt = g.step_s(sc)
    engine = Engine(sc, dt, horizon_s=3600.0)
    jm = engine.jax("rate", 60.0, drop=True, moving=True)  # refuses a step over L/|w| on a moving piece
    for l in sc["link"]:
        assert l["length"] * 3600 / l["free_speed"] >= dt - 1e-9
    assert np.all(np.asarray(jm.off_u)[np.asarray(jm.mv)] >= 1 - 1e-9)


# ---------------------------------------------------------------- S3: grid counts
@pytest.mark.parametrize("n", [3, 5, 10])
@pytest.mark.parametrize("family", g.FAMILIES)
def test_s3_grid_counts(n, family):
    sc = g.grid(11, n=n, family=family)
    junctions = [nd for nd in sc["node"] if nd["node_id"].startswith("J")]
    internal = [l for l in sc["link"] if l["link_id"].startswith("J")]
    assert len(junctions) == n * n
    assert len(internal) == 4 * n * (n - 1)
    assert sum(l["link_id"].startswith("in") for l in sc["link"]) == 4 * n
    assert sum(l["link_id"].startswith("out") for l in sc["link"]) == 4 * n


# ---------------------------------------------------------------- S4: connectivity
@pytest.mark.parametrize("seed", range(10))
def test_s4_every_destination_reachable(seed):
    sc = g.grid(seed)
    paths = g.free_flow_paths(sc)
    for row in sc["demand"]:
        assert row["destination_node_id"] in paths[row["origin_node_id"]][0]


# ---------------------------------------------------------------- S5: conservation
@pytest.mark.parametrize("family", g.FAMILIES)
def test_s5_conservation(family):
    check_conservation(*run_grid(g.grid(3, n=3, family=family)))


# ---------------------------------------------------------------- S6: free-flow known answer
@pytest.mark.parametrize("seed", [1, 4])
def test_s6_free_flow_tts(seed):
    # route choice: at 1% of the demand every vehicle takes a free-flow
    # shortest path (signal grids add red time by design, so are not used)
    sc = g.grid(seed, n=4, family="route_choice", demand_vc=0.01)
    _, run = run_grid(sc)
    assert run.metrics["total_time_spent_veh_h"] == pytest.approx(g.free_flow_tts_veh_h(sc), rel=0.02)


# ---------------------------------------------------------------- S9: E1 keeps its coasting density
def test_s9_e1_coasting_density_is_40():
    engine = Engine(spec.load(E1, "incident"))
    jm = engine.jax("rate", 60.0, drop=True, moving=True)
    mv = np.asarray(jm.mv)
    ks_per_lane = np.asarray(jm.ks)[mv] / np.asarray(jm.params.kappa)[mv] * 150.0
    assert np.allclose(ks_per_lane, 40.0, rtol=1e-12)
