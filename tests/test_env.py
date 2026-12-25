"""Benchmark environments: API checks and known answers (docs/benchmark-format.md)."""

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")
pytest.importorskip("pettingzoo")

from ripple_lab import scenario as spec  # noqa: E402
from ripple_lab.engine_unsim import CorridorBridge, Engine  # noqa: E402
from ripple_lab.env import RippleEnv, RippleParallelEnv  # noqa: E402

SCEN = __import__("pathlib").Path(__file__).resolve().parents[1] / "scenarios"


def e1(variant=None, minutes=None):
    sc = spec.load(SCEN / "e1_corridor.json", variant)
    return sc


def episode(env, policy, seed=None, options=None):
    obs, info = env.reset(seed=seed, options=options)
    total, steps = 0.0, 0
    while True:
        obs, r, term, trunc, info = env.step(policy(env))
        total += r
        steps += 1
        assert env.observation_space.contains(obs)
        if term or trunc:
            return total, info, steps


def test_gymnasium_check_env():
    from gymnasium.utils.env_checker import check_env

    check_env(RippleEnv(e1()), skip_render_check=True)


def test_pettingzoo_parallel_api():
    from pettingzoo.test import parallel_api_test

    parallel_api_test(RippleParallelEnv(e1()), num_cycles=5)


def test_spaces_and_levers():
    env = RippleEnv(e1())
    assert env.levers == ["meter_1", "meter_2", "meter_3", "speed_lane_drop", "speed_incident_site"]
    assert env.action_space.shape == (5,)
    roads = [pc for pc in env.engine.all_pieces if pc.facility not in ("on_ramp", "off_ramp")]
    assert env.observation_space.shape == (len(roads) + 2 * 3 + 1,)
    a = np.array([0.5, 1.0, 0.0, 1.0, 0.0])
    v = env.act_to_levers(a)
    assert v["meter_1"] == pytest.approx(0.5 * env.engine.piece_of["R1"].lane_capacity)
    assert v["speed_lane_drop"] == pytest.approx(100.0) and v["speed_incident_site"] == pytest.approx(20.0)
    assert np.allclose(env.levers_to_act(v), a)


def test_no_control_episode_equals_engine_run():
    """Known answer: rewards sum to minus the engine's time spent, exactly."""
    sc = e1()
    env = RippleEnv(sc)
    total, info, steps = episode(env, lambda env: np.ones(len(env.levers)))
    ref = Engine(sc).run(drop="ltm").metrics["total_time_spent_veh_h"]
    assert -total == pytest.approx(ref, rel=1e-9)
    assert info["episode"]["limit_delay_veh_h"] == 0.0
    assert steps == int(np.ceil(env.engine.tsize / 6))


@pytest.mark.parametrize("variant", [None, "incident"])
def test_alinea_through_env_equals_engine_run(variant):
    """Known answer: ALINEA driven through the environment gives the same
    total time spent as ALINEA run on the engine directly."""
    from experiments.e1_metering import make_alinea

    sc = e1(variant)
    env = RippleEnv(sc)
    ctrl = CorridorBridge(env.engine, spec.to_corridor(sc)).controller(make_alinea())
    total, info, _ = episode(env, lambda env: env.levers_to_act(ctrl(env.observation)))
    e = Engine(sc)
    ref = e.run(controller=CorridorBridge(e, spec.to_corridor(sc)).controller(make_alinea()), drop="ltm")
    assert -total == pytest.approx(ref.metrics["total_time_spent_veh_h"], rel=1e-9)


def test_speed_limit_delay_in_reward():
    """A held limit: the reward adds the unsimulated crossing delay, matching
    the engine's limit_delay_veh_h."""
    sc = e1()
    env = RippleEnv(sc)
    a = env.levers_to_act({"speed_lane_drop": 60.0})
    total, info, _ = episode(env, lambda env: a)
    e = Engine(sc)
    ref = e.run(controller=lambda obs: {"speed_lane_drop": 60.0}, drop="ltm")
    assert info["episode"]["limit_delay_veh_h"] == pytest.approx(ref.metrics["limit_delay_veh_h"], rel=1e-9)
    assert -total == pytest.approx(ref.metrics["total_time_spent_veh_h"] + ref.metrics["limit_delay_veh_h"],
                                   rel=1e-9)


def test_noise_is_seeded():
    env = RippleEnv(e1())
    noise = {"noise": {"level_sd": 0.05, "block_sd": 0.05, "block_s": 600.0, "phi": 0.8}}
    open_ = lambda env: np.ones(len(env.levers))  # noqa: E731
    a, _, _ = episode(env, open_, seed=3, options=noise)
    b, _, _ = episode(env, open_, seed=3, options=noise)
    c, _, _ = episode(env, open_, seed=4, options=noise)
    d, _, _ = episode(env, open_)
    assert a == pytest.approx(b, rel=1e-12) and a != pytest.approx(c, rel=1e-6)
    ref = Engine(e1()).run(drop="ltm").metrics["total_time_spent_veh_h"]
    assert -d == pytest.approx(ref, rel=1e-9)  # back to the deterministic demand


def test_parallel_shared_reward_matches_single_agent():
    sc = e1()
    par = RippleParallelEnv(sc)
    obs, _ = par.reset()
    assert set(obs) == set(par.possible_agents)
    assert par.observation_space("meter_3").shape == (1 + 2 + 1,)  # M8 measure, waiting, demand, time
    total = 0.0
    while par.agents:
        _, rew, term, _, _ = par.step({lv: np.ones(1) for lv in par.agents})
        assert len(set(rew.values())) == 1
        total += next(iter(rew.values()))
    ref = Engine(sc).run(drop="ltm").metrics["total_time_spent_veh_h"]
    assert -total == pytest.approx(ref, rel=1e-9)


@pytest.mark.parametrize("variant", [None, "incident"])
def test_alinea_with_queue_override_equals_engine_run(variant):
    """Known answer: with storage=True the environment reproduces
    Engine.run(storage=True). Declared also: no ramp exceeds its storage.
    That failed on the incident (ramp 1 up to 176 vehicles against 120): the
    override opens the meter, but the incident's queue reaches the merge and
    the ramp can only discharge what the merge accepts. So the check is now
    that a ramp is over storage only while its merge, not the meter, limits
    it (docs/benchmark-format.md)."""
    from experiments.e1_metering import make_alinea

    sc = e1(variant)
    env = RippleEnv(sc, storage=True)
    ctrl = CorridorBridge(env.engine, spec.to_corridor(sc)).controller(make_alinea())
    total, info, _ = episode(env, lambda env: env.levers_to_act(ctrl(env.observation)))
    e = Engine(sc)
    ref = e.run(controller=CorridorBridge(e, spec.to_corridor(sc)).controller(make_alinea()), drop="ltm",
                storage=True)
    assert -total == pytest.approx(ref.metrics["total_time_spent_veh_h"], rel=1e-9)
    if variant is None:
        assert info["episode"]["storage_excess_veh"] < 1.0
    rate_of = {o: r for o, _, r in e.origins}
    for m, (lv, name) in enumerate(e.meters.items()):
        i, j = e.index[name], e.origin_nodes.index(e.ramp_origin_of[lv])
        at_ramp = ref.origin_queue[j] + ref.waiting[i]
        over = at_ramp > e.meter_storage[lv] + 1.0
        out = np.diff(ref.dep[i]) / e.dt * 3600
        cap = e.piece_of[name].lanes * e.piece_of[name].lane_capacity
        need = np.maximum((at_ramp - e.meter_storage[lv]) / e.dt + rate_of[e.ramp_origin_of[lv]], 0.0) * 3600
        allowed = np.minimum(cap, np.maximum(ref.meter_rate[:, m], need))  # what meter + override let out
        assert (out[over] < allowed[over] - 1.0).all()  # merge-limited, not meter-limited


# ---------------------------------------------------------------- signals (24 Dec 2026)
def signals_env(name="signal_isolated", minutes=20, period=5.0):
    return RippleEnv(spec.load(SCEN / f"{name}.json"), control_period_s=period, horizon_s=60.0 * minutes)


@pytest.mark.parametrize("name", ["signal_isolated", "signal_grid_2x2"])
def test_signal_controller_through_env_equals_engine_run(name):
    """Known answer: a controller driving the signals through the environment
    gives its own ``Engine.run``."""
    from ripple_lab.signals import MaxPressure

    env = signals_env(name)
    env.reset()
    c = MaxPressure(env.engine)
    total, info, _ = episode(env, lambda v: v.levers_to_act(c(v.observation)))
    run = env.base.run(MaxPressure(env.base), control_period_s=5.0, drop="ltm")
    assert -total == pytest.approx(run.metrics["total_time_spent_veh_h"], rel=1e-9)


def test_signal_actions_pick_stages_and_wait_for_the_minimum_green():
    env = signals_env()
    obs, _ = env.reset()
    lv = env.levers[-1]
    stages = len(env.engine.signals[lv].stages)
    assert [env.act_to_levers([(k + 0.5) / stages])[lv] for k in range(stages)] == list(range(stages))
    assert env.act_to_levers([1.0])[lv] == stages - 1
    other = np.array([(1 + 0.5) / stages])
    env.step(other)
    first = env.observation.signals[lv]
    for _ in range(12):
        env.step(other)
    assert first[1] or first[0] == 1  # on its way there
    assert env.observation.signals[lv][0] == 1 and not env.observation.signals[lv][1]


def test_signal_env_apis():
    from gymnasium.utils.env_checker import check_env
    from pettingzoo.test import parallel_api_test

    check_env(signals_env("signal_grid_2x2", 5), skip_render_check=True)
    parallel_api_test(RippleParallelEnv(spec.load(SCEN / "signal_grid_2x2.json"), control_period_s=5.0, horizon_s=300.0), num_cycles=5)
