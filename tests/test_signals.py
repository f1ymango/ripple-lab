"""Signals in the UNsim engine: known-answer tests K1-K8, declared in
docs/signals-literature-and-plan.md section 5.2 before any run."""

import copy

import numpy as np
import pytest

from ripple_lab.engine_unsim import Engine
from ripple_lab.scenario import ScenarioError, from_dict
from ripple_lab.signal_scenarios import isolated
from ripple_lab.signals import Actuated, FixedTime, HoldStage, MaxPressure, SignalSpec, SignalState

S = 1800.0  # veh/h saturation flow (link capacity)


def run(sc, ctrl_of, drop=None, horizon_s=3600):
    e = Engine(sc, dt_s=1.0, horizon_s=horizon_s)
    return e, e.run(ctrl_of(e), control_period_s=1.0, drop=drop)


def delay_per_vehicle(e, r, link, k0, k1):
    """Area between the stop-line arrival and departure curves (exact for
    piecewise-linear counts) over vehicles departed, in [k0, k1] steps."""
    i, tau = e.index[link], int(round(e.tau[link]))
    x = r.arr[i, k0 - tau:k1 - tau + 1] - r.dep[i, k0:k1 + 1]
    return np.trapezoid(x, dx=e.dt) / (r.dep[i, k1] - r.dep[i, k0])


def green_runs(stages, stage):
    """Lengths of consecutive green runs of ``stage``."""
    runs, n = [], 0
    for s in stages:
        if s == stage:
            n += 1
        elif n:
            runs.append(n)
            n = 0
    return runs


# --------------------------------------------------------------------------- state machine
def test_state_machine_keeps_min_green_and_intergreen():
    spec = SignalSpec("J", "J", (("a",), ("c",)), intergreen=3, min_green=4, max_green=None, dt=1.0)
    st = SignalState.start(spec)
    shown = [st.step(spec, 1 if k >= 2 else 0) for k in range(12)]
    # free to switch at once from the start; asked at step 2: 3 steps all-red
    assert shown[:2] == [0, 0] and shown[2:5] == [None, None, None] and shown[5] == 1
    st = SignalState(stage=0, count=0)
    shown = [st.step(spec, 1) for _ in range(8)]
    assert shown[:4] == [0, 0, 0, 0] and shown[4:7] == [None] * 3 and shown[7] == 1  # min green first


def test_signal_validation():
    sc = isolated()
    bad = copy.deepcopy(sc)
    bad["levers"][0]["stages"] = [{"stage_id": "w", "link_ids": ["a"]}, {"stage_id": "x", "link_ids": ["b"]}]
    with pytest.raises(ScenarioError, match="exactly one stage"):
        from_dict(bad)
    old = copy.deepcopy(sc)
    old["ripple_scenario"] = "0.1"
    with pytest.raises(ScenarioError, match="0.2"):
        from_dict(old)
    odd = copy.deepcopy(sc)
    odd["levers"][0]["intergreen_s"] = 2.5
    with pytest.raises(ScenarioError, match="whole number"):
        Engine(from_dict(odd), dt_s=1.0)


# --------------------------------------------------------------------------- K1-K4
@pytest.mark.parametrize("drop", [None, "ltm"])
def test_k1_uniform_delay(drop):
    """K1: mean delay per vehicle = (C/2)(1 - g/C)^2 / (1 - v/s), within max(2%, 0.5 s)."""
    e, r = run(isolated(600, 300), lambda e: FixedTime(e, {"J": [30, 20]}), drop)
    for link, v, lam in (("a", 600, 30 / 60), ("c", 300, 20 / 60)):
        want = 60 / 2 * (1 - lam) ** 2 / (1 - v / S)
        got = delay_per_vehicle(e, r, link, 600, 1800)  # 20 whole cycles
        assert abs(got - want) <= max(0.02 * want, 0.5), (link, got, want)


def test_k2_oversaturated():
    """K2: discharge per cycle s*g within one step's flow; growth v - s g / C within 1%."""
    e, r = run(isolated(1200, 300), lambda e: FixedTime(e, {"J": [30, 20]}), horizon_s=2400)
    i = e.index["a"]
    per_cycle = np.diff(r.dep[i, 600:1801:60])
    assert np.all(np.abs(per_cycle - S * 30 / 3600) <= S / 3600)
    # vehicles bound for the west approach: on it and queued at its origin
    o = e.origin_nodes.index("W")
    n = r.occupancy[i, :] + r.origin_queue[o, :]
    slope = np.polyfit(np.arange(600, 1800) / 3600, n[600:1800], 1)[0]
    assert slope == pytest.approx(1200 - S * 30 / 60, rel=0.01)


def test_k3_red_holds_and_vehicles_are_conserved():
    """K3: no outflow on red or in the intergreen; vehicles conserved to 1e-6."""
    e, r = run(isolated(600, 300, minutes=20), lambda e: FixedTime(e, {"J": [30, 20]}))
    out = np.diff(r.dep, axis=1)
    st = r.signal_stage[:, 0]
    assert np.all(out[e.index["a"], st != 0] == 0) and np.all(out[e.index["c"], st != 1] == 0)
    entered = r.arr[[e.index["a"], e.index["c"]], -1].sum()
    left = r.dep[[e.index["b"], e.index["d"]], -1].sum()
    demanded = sum(rate.sum() for _, _, rate in e.origins) * e.dt  # the engine's own demand steps
    assert entered == pytest.approx(demanded, abs=1e-6)
    assert left == pytest.approx(entered, abs=1e-6)


def series():
    """W -a-> J1 -m (0.1 km)-> J2 -b-> E, with cross streets c (J1) and e (J2)."""
    L = lambda lid, a, b, km: {"link_id": lid, "from_node_id": a, "to_node_id": b, "directed": True,  # noqa: E731
                               "facility_type": "road", "length": km, "lanes": 1, "free_speed": 50,
                               "capacity": 1800, "rpl_jam_density": 150}
    sig = lambda node, main, cross: {"lever_id": node, "type": "signal", "node_id": node,  # noqa: E731
                                     "stages": [{"stage_id": "main", "link_ids": [main]},
                                                {"stage_id": "cross", "link_ids": [cross]}],
                                     "intergreen_s": 5, "min_green_s": 5}
    nodes = [{"node_id": n} for n in ("W", "J1", "J2", "E", "S1", "N1", "S2", "N2")]
    links = [L("a", "W", "J1", 0.5), L("m", "J1", "J2", 0.1), L("b", "J2", "E", 0.5),
             L("c", "S1", "J1", 0.5), L("n1", "J1", "N1", 0.5), L("e", "S2", "J2", 0.5), L("n2", "J2", "N2", 0.5)]
    splits = [{"from_link_id": "a", "to_link_id": "n1", "share": 0.0}, {"from_link_id": "c", "to_link_id": "m", "share": 0.0},
              {"from_link_id": "m", "to_link_id": "n2", "share": 0.0}, {"from_link_id": "e", "to_link_id": "b", "share": 0.0}]
    return from_dict({"ripple_scenario": "0.2", "name": "two junctions in series", "config": isolated()["config"],
                      "node": nodes, "link": links,
                      "demand": [{"origin_node_id": "W", "destination_node_id": "E",
                                  "profile": {"minutes": [0, 20], "veh_h": [900, 900]}}],
                      "behaviour": {"model": "fixed_splits", "splits": splits},
                      "levers": [sig("J1", "a", "c"), sig("J2", "m", "e")]})


@pytest.mark.parametrize("drop", [None, "ltm"])
def test_k4_spillback(drop):
    """K4: m held on red fills to lanes x L x k_jam (within 1 veh); then J1
    passes nothing into it while its own green continues."""
    e, r = run(series(), lambda e: HoldStage({"J1": 0, "J2": 1}), drop, horizon_s=1200)
    i = e.index["m"]
    storage = 1 * 0.1 * 150
    assert r.occupancy[i].max() == pytest.approx(storage, abs=1.0)
    full = np.nonzero(r.occupancy[i] >= storage - 1e-6)[0][0]
    assert np.all(np.diff(r.arr[i, full:]) <= 1e-9)
    assert np.all(r.signal_stage[full:, 0] == 0)  # J1 green for a all along


def test_k5_python_and_jax_paths_agree():
    """K5: same schedule, no drop: cumulative counts within 1e-6 veh."""
    sc = isolated(600, 300)
    e = Engine(sc, dt_s=1.0, horizon_s=1800)
    py = e.run(FixedTime(e, {"J": [30, 20]}), control_period_s=1.0)
    jx = e.run(FixedTime(e, {"J": [30, 20]}), control_period_s=1.0, drop="ltm")  # capacity_drop is 0
    assert np.abs(py.arr - jx.arr).max() < 1e-6 and np.abs(py.dep - jx.dep).max() < 1e-6
    assert np.array_equal(py.signal_stage, jx.signal_stage)


def test_k6_turning_fractions():
    """K6: c's vehicles leave J by the given turning fractions, within 1e-6."""
    sc = isolated(0, 600, minutes=10, extra_exit=True, south_turns={"b": 0.2, "x": 0.3})
    e, r = run(sc, lambda e: FixedTime(e, {"J": [20, 30]}), horizon_s=1800)
    into = {l: r.arr[e.index[l], -1] for l in ("b", "d", "x")}
    total = sum(into.values())
    assert total == pytest.approx(sum(rate.sum() for _, _, rate in e.origins) * e.dt, abs=1e-6)
    for l, f in (("b", 0.2), ("d", 0.5), ("x", 0.3)):
        assert into[l] / total == pytest.approx(f, abs=1e-6)


def test_k7_actuated_at_saturation_is_fixed_time():
    """K7: oversaturated on both approaches, actuated runs its maximum greens."""
    e, r = run(isolated(1200, 900), lambda e: Actuated(e, {"J": 30.0}), horizon_s=2400)
    st = r.signal_stage[600:, 0]
    assert set(green_runs(st, 0)[1:-1]) == {30} and set(green_runs(st, 1)[1:-1]) == {30}
    ft = Engine(isolated(1200, 900), dt_s=1.0, horizon_s=2400)
    rf = ft.run(FixedTime(ft, {"J": [30, 30]}), control_period_s=1.0)
    # same discharge per cycle once both are oversaturated
    i = e.index["a"]
    assert np.diff(r.dep[i, 900:2101:70]) == pytest.approx(np.diff(rf.dep[i, 900:2101:70]), abs=S / 3600)


@pytest.mark.parametrize("mode", ["switch", "split"])
def test_k8_max_pressure_work_conservation(mode):
    """K8: an empty stage gets no green beyond its minimum (switch: none)."""
    e, r = run(isolated(0, 600, minutes=20), lambda e: MaxPressure(e, mode=mode, interval_s=31, cycle_s=62))
    st = r.signal_stage[:, 0]
    first = np.nonzero(st == 1)[0][0]
    west = green_runs(st[first:], 0)
    if mode == "switch":
        assert west == []
    else:
        demand_on = st[first:1200]  # while vehicles keep arriving
        assert max(green_runs(demand_on, 0), default=0) <= 5  # the minimum green
    # and it serves the busy approach: everything gets through
    assert r.metrics["vehicles_left_at_horizon"] == pytest.approx(0.0, abs=1e-6)


def test_merge_priority_does_not_act_at_signals():
    """Rule 8 check: merge_priority weights road links against on-ramps; with
    no ramps every incoming link has the same priority, so it cannot change a
    signalised junction."""
    out = []
    for p in (0.75, 0.95):
        sc = isolated(900, 600, extra_exit=True, south_turns={"b": 0.5, "x": 0.0})
        sc["physics"] = {"merge_priority": p}
        e, r = run(sc, lambda e: MaxPressure(e))
        out.append(r.dep)
    assert np.abs(out[0] - out[1]).max() < 1e-9


def test_scenario_files_match_builders():
    """scenarios/signal_*.json are the builders' output (no drift)."""
    from ripple_lab.scenario import load
    from ripple_lab.signal_scenarios import kouvelas_grid

    assert load("scenarios/signal_isolated.json") == isolated()
    assert load("scenarios/signal_grid_2x2.json") == kouvelas_grid()
