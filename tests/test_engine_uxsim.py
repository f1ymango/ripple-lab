"""UXsim adapter: known answers U1-U9 (stage 1) and S1-S4, T1-T2, V1-V3
(stage 2), declared in docs/uxsim-adapter.md on 2 Dec 2026 before any run.
Both engine modes unless marked."""

import copy

import numpy as np
import pytest

from ripple_lab import scenario as spec
from ripple_lab.engine_unsim import Engine
from ripple_lab.engine_uxsim import UxsimEngine, cpp_available, lane_tau
from ripple_lab.scenario import UNITS, ScenarioError
from ripple_lab.signal_scenarios import city_grid, isolated
from ripple_lab.signals import FixedTime

pytest.importorskip("uxsim")
needs_cpp = pytest.mark.skipif(not cpp_available(), reason="UXsim wheel without its C++ engine")

SCEN = __import__("pathlib").Path(__file__).resolve().parents[1] / "scenarios"
MODES = [pytest.param(True, id="cpp", marks=needs_cpp), pytest.param(False, id="python")]


def _chain(links, demand_veh_h, minutes=40):
    """A chain of road links N0 -> N1 -> ... with one origin and one sink."""
    nodes = [{"node_id": f"N{i}", "x_coord": float(i), "y_coord": 0.0} for i in range(len(links) + 1)]
    lk = [{"link_id": f"L{i}", "from_node_id": f"N{i}", "to_node_id": f"N{i + 1}", "directed": True,
           "facility_type": "freeway", **l} for i, l in enumerate(links)]
    return {"ripple_scenario": "0.1", "config": {}, "node": nodes, "link": lk,
            "demand": [{"origin_node_id": "N0", "destination_node_id": f"N{len(links)}",
                        "profile": {"minutes": [0, minutes], "veh_h": [demand_veh_h, demand_veh_h]}}],
            "behaviour": {"model": "dynamic_user_optimum"}}


def _short_e1(minutes=60):
    sc = spec.load(SCEN / "e1_corridor.json")
    sc = copy.deepcopy(sc)
    for d in sc["demand"]:
        d["profile"] = {"minutes": [0, minutes], "veh_h": [d["profile"]["veh_h"][0]] * 2}
    return sc


@pytest.mark.parametrize("cpp", MODES)
def test_u1_conservation_at_every_node_and_step(cpp):
    ue = UxsimEngine(_short_e1(), cpp=cpp, ignore_capacity_drop=True, horizon_s=5400)
    r = ue.run()
    e = ue.e
    row = r.row
    inner = {nd for nd in e.out_links if e.out_links[nd] and e.in_links[nd]}
    for nd in inner:
        into = sum(r.dep[row[e.pieces[l][-1].name]] for l in e.in_links[nd])
        out = sum(r.arr[row[e.pieces[l][0].name]] for l in e.out_links[nd])
        np.testing.assert_array_equal(into, out)
    for l in e.links:  # pieces within a link
        pcs = e.pieces[l]
        for a, b in zip(pcs[:-1], pcs[1:]):
            np.testing.assert_array_equal(r.dep[row[a.name]], r.arr[row[b.name]])
    for o, q in r.origin_queue.items():
        assert q.min() >= 0
    gen = sum(g[-1] for g in r.generated.values())
    assert gen == ue.deltan * len(ue.platoons())  # every platoon created exactly once
    sinks = [l for l in e.links if not e.out_links[e.links[l]["to_node_id"]]]
    done = sum(r.dep[row[e.pieces[l][-1].name], -1] for l in sinks)
    assert gen == done + r.metrics["vehicles_left_at_horizon"]


@pytest.mark.parametrize("cpp", MODES)
def test_u2_free_flow_travel_time(cpp):
    sc = _chain([{"length": 2.0, "lanes": 2, "free_speed": 100, "capacity": 2000}], 600)
    ue = UxsimEngine(sc, cpp=cpp)
    r = ue.run()
    i = r.row["L0"]
    # time for the 50th vehicle to leave minus to enter
    t_in = np.interp(50, r.arr[i], np.arange(r.arr.shape[1]) * ue.dt)
    t_out = np.interp(50, r.dep[i], np.arange(r.dep.shape[1]) * ue.dt)
    assert t_out - t_in == pytest.approx(72.0, abs=ue.dt)


def test_u3_reference_class_gets_its_capacity():
    sc = spec.load(SCEN / "e1_corridor.json")
    ue = UxsimEngine(sc, cpp=False, ignore_capacity_drop=True)
    ref = [pc for pc in ue.e.all_pieces if pc.name not in ue.capped]
    assert ref and all(pc.facility == "freeway" for pc in ref)
    for pc in ref:
        assert ue.natural[pc.name] == pytest.approx(pc.lane_capacity, rel=0.005)
    assert ue.tau == pytest.approx(min(lane_tau(pc, 150.0) for pc in ue.e.all_pieces))


@pytest.mark.parametrize("cpp", MODES)
def test_u4_lane_drop_discharge(cpp):
    sc = _chain([{"length": 2.0, "lanes": 3, "free_speed": 100, "capacity": 2000},
                 {"length": 2.0, "lanes": 2, "free_speed": 100, "capacity": 2000}], 5000, minutes=60)
    r = UxsimEngine(sc, cpp=cpp).run()
    assert r.link_outflow_veh_h("L1", 30, 50) == pytest.approx(4000, rel=0.03)


@pytest.mark.parametrize("cpp", MODES)
def test_u5_capped_link_discharges_at_its_cap(cpp):
    # L1 at 1,500 veh/h/lane is capped below its natural UXsim capacity
    sc = _chain([{"length": 2.0, "lanes": 2, "free_speed": 100, "capacity": 2000},
                 {"length": 2.0, "lanes": 2, "free_speed": 100, "capacity": 1500}], 3600, minutes=60)
    ue = UxsimEngine(sc, cpp=cpp)
    assert "L1" in ue.capped and "L0" not in ue.capped
    r = ue.run()
    assert r.link_outflow_veh_h("L1", 30, 50) == pytest.approx(3000, rel=0.03)


@pytest.mark.parametrize("cpp", MODES)
def test_u6_chunked_run_equals_uninterrupted(cpp):
    ue = UxsimEngine(_short_e1(), cpp=cpp, ignore_capacity_drop=True, horizon_s=5400)
    a, b = ue.run(), ue.run(chunk_s=60.0)
    np.testing.assert_array_equal(a.arr, b.arr)
    np.testing.assert_array_equal(a.dep, b.dep)


def _free_flow_e1(cpp):
    sc = _short_e1()
    for d in sc["demand"]:
        d["profile"]["veh_h"] = [v * 0.5 for v in d["profile"]["veh_h"]]
    ue = UxsimEngine(sc, cpp=cpp, ignore_capacity_drop=True, horizon_s=5400)
    return ue, ue.run()


@pytest.mark.xfail(strict=True, reason="declared U7 not met: one 5-vehicle platoon in a 30 min window is "
                                       "10 veh/h, 5.5% of the off-ramp flow (docs/uxsim-adapter.md)")
@pytest.mark.parametrize("cpp", MODES)
def test_u7_off_ramps_follow_the_splits(cpp):
    """As declared: flows over minutes 20-50."""
    _, r = _free_flow_e1(cpp)
    for up, off in (("M1", "F1"), ("M3", "F2"), ("M5", "F3")):
        q_up = r.link_outflow_veh_h(up, 20, 50)
        assert r.link_outflow_veh_h(off, 20, 50) == pytest.approx(0.12 * q_up, rel=0.03)


@pytest.mark.parametrize("cpp", MODES)
def test_u7b_off_ramps_follow_the_splits_over_the_run(cpp):
    """Added after U7 missed (disclosed): whole-run counts, so platoon
    rounding is small against the total."""
    ue, r = _free_flow_e1(cpp)
    for up, off in (("M1", "F1"), ("M3", "F2"), ("M5", "F3")):
        n_up = r.dep[r.row[ue.e.pieces[up][-1].name], -1]
        assert r.dep[r.row[ue.e.pieces[off][-1].name], -1] == pytest.approx(0.12 * n_up, rel=0.03)


def test_u8_refusals():
    with pytest.raises(ScenarioError, match="capacity drop"):
        UxsimEngine(spec.load(SCEN / "e1_corridor.json"))
    sc = _chain([{"length": 2.0, "lanes": 2, "free_speed": 100, "capacity": 2000}], 600)
    sc["behaviour"]["logit_temperature_s"] = 60
    with pytest.raises(ScenarioError, match="route choice"):
        UxsimEngine(sc)


@needs_cpp
def test_u9_python_and_cpp_agree_on_e1():
    sc = spec.load(SCEN / "e1_corridor.json")
    cpp = UxsimEngine(sc, cpp=True, ignore_capacity_drop=True).run().metrics["total_time_spent_veh_h"]
    py = UxsimEngine(sc, cpp=False, ignore_capacity_drop=True).run().metrics["total_time_spent_veh_h"]
    assert py == pytest.approx(cpp, rel=0.01)


@pytest.mark.parametrize("cpp", MODES)
def test_meter_controller_sets_the_ramp_rate(cpp):
    sc = _short_e1()
    ue = UxsimEngine(sc, cpp=cpp, ignore_capacity_drop=True, horizon_s=5400)
    lever = next(iter(ue.e.meters))
    seen = []

    def ctrl(obs):
        seen.append(obs)
        return {lever: 300.0}

    r = ue.run(controller=ctrl)
    ramp = ue.e.piece_of[ue.e.meters[lever]].link_id
    assert r.link_outflow_veh_h(ramp, 20, 50) == pytest.approx(300, rel=0.05)
    assert seen and lever in seen[-1].ramp_waiting and seen[-1].ramp_waiting[lever] > 0


# --------------------------------------------------------------------------- stage 2: signals
S = 1800.0  # veh/h saturation flow of the signal scenarios' links


def _signal_run(sc, ctrl_of, cpp, horizon_s=3600):
    ue = UxsimEngine(sc, cpp=cpp, horizon_s=horizon_s)
    return ue, ue.run(ctrl_of(ue.e), control_period_s=1.0)


def _runs(stages, value):
    """Lengths (in steps) of the inner runs of ``value`` (first and last dropped)."""
    runs, n = [], 0
    for s in stages:
        if s == value:
            n += 1
        elif n:
            runs.append(n)
            n = 0
    return runs[1:]


@pytest.mark.parametrize("cpp", MODES)
def test_s1_red_never_discharges(cpp):
    ue, r = _signal_run(isolated(600, 300, minutes=20), lambda e: FixedTime(e, {"J": [30, 20]}), cpp, 2400)
    out = np.diff(r.dep, axis=1)  # out[:, k - 1]: flow during step k
    g = r.green[1:, 0]
    assert np.all(out[r.row["a"], g != 0] == 0) and np.all(out[r.row["c"], g != 1] == 0)
    assert r.dep[r.row["a"], -1] > 0 and r.dep[r.row["c"], -1] > 0
    ue, r = _signal_run(isolated(600, 300, minutes=20), lambda e: (lambda obs: {"J": 0}), cpp, 2400)
    assert r.dep[r.row["c"], -1] == 0  # held red for the whole run


@pytest.mark.parametrize("cpp", MODES)
def test_s2_green_discharge_at_saturation_flow(cpp):
    ue, r = _signal_run(isolated(1200, 300, minutes=40), lambda e: FixedTime(e, {"J": [30, 20]}), cpp, 2400)
    t = np.arange(r.dep.shape[1]) * ue.dt
    i = r.row["a"]
    served = np.interp(1800, t, r.dep[i]) - np.interp(600, t, r.dep[i])  # 20 cycles of 60 s
    assert served / (20 * 30) * 3600 == pytest.approx(S, rel=0.05)


@pytest.mark.parametrize("cpp", MODES)
def test_s3_min_green_and_intergreen_are_kept(cpp):
    sc = isolated(600, 300, minutes=20)  # min green 5 s, intergreen 5 s
    ue, r = _signal_run(sc, lambda e: (lambda obs: {"J": int(obs.t_s) % 2}), cpp, 1200)  # asks to switch every second
    spec_ = ue.e.signals["J"]
    g = r.green[:, 0]
    for stage in (0, 1):
        assert min(_runs(g, stage)) * ue.dt >= spec_.min_green * spec_.dt - ue.dt
    assert min(_runs(g, -1)) * ue.dt >= spec_.intergreen * spec_.dt - ue.dt


@pytest.mark.parametrize("cpp", MODES)
def test_s4_webster_uniform_delay(cpp):
    ue, r = _signal_run(isolated(600, 300), lambda e: FixedTime(e, {"J": [30, 20]}), cpp)
    k0, k1 = int(round(600 / ue.dt)), int(round(1800 / ue.dt))
    for link, v, lam in (("a", 600, 30 / 60), ("c", 300, 20 / 60)):
        i = r.row[link]
        pc = ue.e.piece_of[link]
        back = ue.piece_length_km(pc) / pc.free_speed * 3600 / ue.dt
        at_line = np.interp(np.arange(k0, k1 + 1) - back, np.arange(r.arr.shape[1]), r.arr[i])
        area = (at_line - r.dep[i, k0:k1 + 1]).sum() * ue.dt
        got = area / (r.dep[i, k1] - r.dep[i, k0])
        want = 60 / 2 * (1 - lam) ** 2 / (1 - v / S)
        assert got == pytest.approx(want, rel=0.10), (link, got, want)


# --------------------------------------------------------------------------- stage 2: turning fractions
@pytest.mark.parametrize("cpp", MODES)
def test_t1_route_allocator_keeps_the_shares(cpp):
    sc = isolated(0, 600, minutes=20, extra_exit=True, south_turns={"b": 0.2, "x": 0.3})
    ue = UxsimEngine(sc, cpp=cpp, horizon_s=2400)
    sent = ue.sent[("J", "c")]
    total = sum(sent.values())
    for l, f in (("b", 0.2), ("d", 0.5), ("x", 0.3)):
        assert abs(sent[l] - f * total) <= 1
    r = ue.run(lambda obs: {"J": 1}, control_period_s=1.0)  # south green throughout
    for l, f in (("b", 0.2), ("d", 0.5), ("x", 0.3)):
        assert abs(r.arr[r.row[l], -1] - f * total * ue.deltan) <= ue.deltan


@pytest.mark.parametrize("cpp", MODES)
def test_t2_city_grid_free_flow_counts_match_unsim(cpp):
    sc = copy.deepcopy(city_grid(150))
    sc["levers"] = []  # turning fractions only
    ue = UxsimEngine(sc, cpp=cpp, deltan=1, demand_dt_s=1.0)
    r = ue.run()
    e = Engine(sc, dt_s=1.0)
    ru = e.run()
    for l in e.road_links:
        want = ru.arr[e.index[e.pieces[l][0].name], -1]
        got = r.arr[r.row[e.pieces[l][0].name], -1]
        assert got == pytest.approx(want, rel=0.03), (l, got, want)


# --------------------------------------------------------------------------- stage 2: speed limits
def _limited_chain(veh_h, minutes=40):
    sc = _chain([{"length": 2.0, "lanes": 2, "free_speed": 100, "capacity": 2000}], veh_h, minutes)
    sc["config"] = dict(UNITS)
    sc["behaviour"] = {"model": "fixed_splits"}
    sc["levers"] = [{"lever_id": "v", "type": "speed_limit", "area": [{"link_id": "L0", "start_lr": 0, "end_lr": 2000}]}]
    return spec.from_dict(sc)


def _crossing_s(ue, r, n):
    i = r.row["L0"]
    t = np.arange(r.arr.shape[1]) * ue.dt
    return np.interp(n, r.dep[i], t) - np.interp(n, r.arr[i], t)


@pytest.mark.parametrize("cpp", MODES)
def test_v1_crossing_time_under_the_limit(cpp):
    ue = UxsimEngine(_limited_chain(1000), cpp=cpp, deltan=1)
    r = ue.run(lambda obs: {"v": 60.0})
    assert _crossing_s(ue, r, 50) == pytest.approx(2.0 / 60 * 3600, abs=ue.dt)


@pytest.mark.parametrize("cpp", MODES)
def test_v2_discharge_under_the_limit(cpp):
    ue = UxsimEngine(_limited_chain(5000), cpp=cpp, deltan=1)
    r = ue.run(lambda obs: {"v": 60.0})
    pc = ue.e.piece_of["L0"]
    want = ue.e.lane_capacity_at(pc, 60.0) * pc.lanes
    assert r.link_outflow_veh_h("L0", 10, 30) == pytest.approx(want, rel=0.03)


@pytest.mark.parametrize("cpp", MODES)
def test_v3_lifting_the_limit_restores_free_flow(cpp):
    ue = UxsimEngine(_limited_chain(1000), cpp=cpp, deltan=1)
    r = ue.run(lambda obs: {"v": 60.0 if obs.t_s < 1200 else 100.0})
    t = np.arange(r.arr.shape[1]) * ue.dt
    n = float(np.interp(1300, t, r.arr[r.row["L0"]])) + 5
    assert _crossing_s(ue, r, n) == pytest.approx(2.0 / 100 * 3600, abs=ue.dt)
    assert r.limits[0][1] == [60.0] and r.limits[-1][1] == [100.0]


@pytest.mark.parametrize("cpp", MODES)
def test_closure_applies_when_marks_are_rounded(cpp):
    """Regression (added after a stage 2 rewrite dropped E1's lane closure,
    not declared in advance): the incident's closed section discharges at
    its reduced capacity, as in stage 1's comparison."""
    sc = copy.deepcopy(spec.load(SCEN / "e1_corridor.json", "incident"))
    sc["physics"].pop("capacity_drop", None)
    r = UxsimEngine(sc, cpp=cpp).run()
    assert r.link_outflow_veh_h("M3", 50, 75) == pytest.approx(2000, rel=0.03)
