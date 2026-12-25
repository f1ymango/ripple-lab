"""Watching a city and forming a belief about it: known answers."""

import numpy as np
import pytest

pytest.importorskip("ziglang")

from ripple_lab import learned_belief as lb  # noqa: E402
from ripple_lab import watching as wa  # noqa: E402
from ripple_lab import world_core as wc  # noqa: E402
from ripple_lab.generators import grid  # noqa: E402
from ripple_lab.rollout import right_of_way  # noqa: E402
from ripple_lab.supervisor import District  # noqa: E402

GRID = grid(1, 4, "route_choice")


@pytest.fixture(scope="module")
def d():
    return District("grid-1", GRID, drop=0.3)


@pytest.fixture(scope="module")
def streets():
    """A real district: skipped where the map tools are not installed or no map is stored."""
    try:
        return wa.imagined("toronto-annex", 6)
    except (ImportError, OSError) as e:
        pytest.skip(f"no city maps here: {e}")


def test_without_noise_and_with_the_trips_told_the_truth_foresees_every_day_exactly(d, monkeypatch):
    h = wa.Hidden(0.2, 0.4, 0.3, 0.9)
    city = wa.believed(d, h.share, h.follow, h.drop, right_of_way(d.sc, h.major))
    with monkeypatch.context() as m:
        m.setattr(wa, "measured", lambda rng, on, gone, wait: (on, gone, wait))
        m.setattr(wa, "FLOW", 1e-9)
        rec, trips = wa.days_in(city, d, np.random.default_rng(3), 2)
    t = wa.foresee(city, rec, (rec.on[:, :1], rec.wait[:, :1]), trips=trips)  # from the empty city on
    np.testing.assert_allclose(t[:, :, 0], rec.on[:, 1:], atol=0.05)
    np.testing.assert_allclose(t[:, :, 1], rec.gone, atol=0.05)
    usual = wa.believed(d, 1, 1, wc.DROP)
    assert wa.ahead(city, rec, rec.on, (2, 4, 6), trips=trips) < 0.2 * wa.ahead(usual, rec, rec.on, (2, 4, 6), trips=trips)
    assert wa.misfit(city, rec, trips).sum() < 0.2 * wa.misfit(usual, rec, trips).sum()


@pytest.mark.parametrize("seed", [5, 6])
def test_replaying_finds_what_an_imagined_city_hides(streets, seed):
    """From 24 noisy days with unknown trips. Eight do not tell how much of the advice drivers count."""
    d = streets
    h = wa.Hidden(0.2, 0.4, 0.3, 0.5)
    rec, _ = wa.days_in(wa.believed(d, h.share, h.follow, h.drop), d, np.random.default_rng(seed), 24)
    B, J = wa.replay(d, rec, np.random.default_rng(0), 40, 20)
    share, follow, drop = B[np.argmin(wa.score(J))]
    assert np.log(share / h.share) == pytest.approx(0, abs=0.25)
    assert follow == pytest.approx(h.follow, abs=0.1)
    assert drop == pytest.approx(h.drop, abs=0.03)


def test_the_share_misplaced_is_known_for_a_simple_case(d, monkeypatch):
    """Foreseeing 80 of 100 vehicles, all in the right place, misplaces 20%; days with fewer than 50 do not count."""
    on = np.zeros((2, wa.P + 1, d.n))
    on[0, :, 0], on[1, :, 0] = 100.0, 10.0
    rec = wa.Record(np.zeros((2, 60 * wa.P, 1)), (), on, on[:, 1:], np.zeros((2, wa.P + 1, 1)))
    monkeypatch.setattr(wa, "foresee", lambda pre, r, seen, periods, arrivals=None, trips=None: 0.8 * np.stack([on[:, 1:periods + 1]] * 2, 2))
    assert wa.ahead({}, rec, on, (2, 4)) == pytest.approx(0.2)


def test_nothing_hidden_reaches_the_learner():
    """What a belief is built on is the same for a city that hides something and for one that does not."""
    plain, hides = District("grid-1", GRID), District("grid-1", GRID, major=0.9, switch=0.2, follow=0.3)
    right = np.where(np.arange(plain.n) % 3 == 0, 2.0, 1.0)
    a, b = (wa.believed(x, 0.5, 0.6, 0.17, right) for x in (plain, hides))
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_array_equal(np.asarray(a[k]), np.asarray(b[k]), err_msg=k)


def test_roads_that_compete_share_a_way_out(d):
    number, group = wa.rivals(d.g)
    ways = [set(np.asarray(d.g.mj)[np.asarray(d.g.mi) == i]) for i in range(d.n)]
    for j in np.unique(group[number >= 0]):
        at = np.flatnonzero((group == j) & (number >= 0))
        assert sorted(number[at]) == list(range(len(at))) and len(at) > 1
        assert all(any(ways[a] & ways[b] for b in at if b != a) for a in at)


def test_the_least_wrong_option_is_held_and_none_when_equal_rights_are_better():
    number, group = np.array([0, 1, 0, 1, 0]), np.array([0, 0, 1, 1, 2])
    past = np.full((1 + len(wa.STRENGTH) * wa.ROADS, 3), 100.0)
    past[1 + 2 * wa.ROADS + 1, 0] = 50.0  # junction 0: its second road first, third strength
    past[1 + 2 * wa.ROADS + 1, 1] = 95.0  # junction 1: too little to believe it
    past[1, 2] = 0.0  # junction 2 has a single road: nothing to decide
    g = wa.gains(past, number, group)
    assert np.isinf(g[2]).all() and np.isinf(g[0, :, 2:]).all()
    np.testing.assert_array_equal(wa.options(np.ones(5), number, group, g + wa.MARGIN), [1, wa.STRENGTH[2], 1, 1, 1])


def test_no_two_junctions_tested_together_share_a_link(d):
    _, group = wa.rivals(d.g)
    part = wa.apart(d.g, group)
    a, b = group[np.asarray(d.g.mi)], group[np.asarray(d.g.mj)]
    at = (a >= 0) & (b >= 0) & (a != b)
    assert (part >= 0).all() and (part[a[at]] != part[b[at]]).all()


def test_evidence_of_a_single_odd_day_is_not_believed():
    e = np.full((10, 2, len(wa.STRENGTH), wa.ROADS), np.inf)
    e[:, :, :, :2] = 1.0
    e[0, 0, 1, 0] = -500.0  # junction 0: one day speaks loudly for its first road, the others against it
    e[:, 1, 1, 0] = -20.0 + np.arange(10)  # junction 1: every day speaks for it
    say = wa.lasting(e)
    np.testing.assert_array_equal(wa.options(np.ones(4), np.array([0, 1, 0, 1]), np.array([0, 0, 1, 1]), say), [1, 1, wa.STRENGTH[1], 1])


def test_watching_finds_which_road_goes_first(streets):
    """Where the largest road goes first by nine to one, most roads found are the right ones, but by no means all: over 48
    cities of the engine it was 341 to 196. With equal rights fewer are found."""
    d = streets
    number, group = wa.rivals(d.g)
    found = {}
    for major in (0.9, 0.5):
        real = right_of_way(d.sc, major)
        rec, _ = wa.days_in(wa.believed(d, 1, 1, wc.DROP, real), d, np.random.default_rng(1), 16)
        right = wa.options(d.g.cap, number, group, wa.lasting(wa.evidence(d, rec, (1, 1, wc.DROP), np.ones(d.n))))
        found[major] = (int(((right > 1) & (real > 1)).sum()), int(((right > 1) & (real <= 1)).sum()))
    assert found[0.9][0] >= 1.5 * found[0.9][1] and found[0.9][0] >= 5
    assert sum(found[0.5]) < sum(found[0.9])


def test_what_was_learned_is_saved_and_read_back(tmp_path):
    rng = np.random.default_rng(0)
    nets = lb.Learned(lb.network([6, 8, 8, 1], rng), lb.network([4, 8, 8, 1], rng), [lb.network([5, 8, 8, 1], rng) for _ in range(3)])
    nets.save(tmp_path / "x.npz")
    back, x = lb.read(tmp_path / "x.npz"), rng.normal(size=(3, 4))
    np.testing.assert_array_equal(lb.play(back.corner, x), lb.play(nets.corner, x))
    np.testing.assert_array_equal(back.whole[2][0], nets.whole[2][0])
    assert len(back.names) == 3


def test_a_small_network_learns_a_known_rule():
    pytest.importorskip("optax")
    make = lambda rng: (x := rng.normal(size=(128, 2)), np.abs(x[:, 0]) - x[:, 1], np.ones(128))  # noqa: E731
    x = np.random.default_rng(9).normal(size=(500, 2)).astype(np.float32)
    miss = lambda n: float(np.mean((lb.play(n, x)[:, 0] - (np.abs(x[:, 0]) - x[:, 1])) ** 2))  # noqa: E731
    _, best = lb.learn(make, miss, lb.network([2, 32, 1], np.random.default_rng(0)), 1500)
    assert best < 0.01


# ---------------------------------------------------------------- without trials
def test_ordinary_days_are_the_same_days_without_the_trials(d):
    a, on_a, arr_a, trips_a = wa.watch(d, np.random.default_rng(8), 2)
    b, on_b, arr_b, trips_b = wa.watch(d, np.random.default_rng(8), 2, trials=False)
    np.testing.assert_array_equal(arr_a, arr_b)
    np.testing.assert_array_equal(trips_a, trips_b)
    assert wa.shown(a) and not wa.shown(b)
    assert (b.setting[0] == 1).all() and (b.setting[2] == 0).all()
    assert not np.allclose(on_a, on_b)  # the trials did something


def test_without_advice_nobody_can_tell_whether_drivers_follow_it(d):
    rec, *_ = wa.watch(d, np.random.default_rng(8), 2, trials=False)
    a, b = (wa.judge(wa.believed(d, 0.4, f, 0.1), rec) for f in (0.0, 1.0))
    np.testing.assert_array_equal(a, b)
    B = wa.askable(np.array([(1.0, 1.0, 0.1), (0.4, 0.0, 0.1), (0.4, 1.0, 0.1)]), rec)
    assert B.tolist() == [[1.0, 0.5, 0.1], [0.4, 0.5, 0.1]]
    belief, right = lb.learned(None, d, rec, 2, np.random.default_rng(0), first=4, more=2)["watched"]
    assert np.isnan(belief[1]) and np.isfinite(belief[[0, 2]]).all() and len(right) == d.n


def test_what_is_unknown_is_spread_over_the_guessed_days(d):
    right = np.ones(d.n)
    f = [x["follow"] for x in wa.possible(d, (0.3, wa.UNKNOWN, 0.1), right, 12)]
    assert f[0] == 0.5 and np.diff([0, *np.sort(f), 1]).max() < 2 / 12  # no large gap
    assert min(f[:3]) < 0.25 and max(f[:3]) > 0.7  # the few that the search looks at span it too
    assert {x["follow"] for x in wa.possible(d, (0.3, 0.8, 0.1), right, 12)} == {0.8}


def test_days_on_duty_hold_what_was_shown_and_what_was_measured(monkeypatch):
    """Without measuring errors the record is the engine's own day, advice as shown, not as followed."""
    from ripple_lab import supervisor as sv

    city = District("grid-1", GRID, follow=0.3)
    i = int(city.net.inner[0])

    class Shows:
        def __init__(self, day, seed):
            pass

        def decide(self, p, seen):
            now = sv._idle(city.n)
            now[3][i] = 240.0 * (4 <= p < 12)
            return now

    with monkeypatch.context() as m:
        m.setattr(sv.Sensors, "ON", 0.0)
        m.setattr(sv.Sensors, "FLOW", 0.0)
        rec = wa.on_duty(city, np.random.default_rng(2), 2, Shows)
    assert (rec.setting[3][:, i, 4:12] == 240).all() and rec.setting[3].sum() == 2 * 8 * 240
    entered = rec.on[:, 1:] - rec.on[:, :-1] + rec.gone  # links that vehicles enter from outside alone
    came = rec.arrivals.reshape(2, wa.P, 60, -1).sum(2)
    for a in np.flatnonzero(city.g.origin >= 0):
        o = city.g.origin[a]
        if (city.g.mj != a).all():
            np.testing.assert_allclose(entered[:, :, a], came[:, :, o] - np.diff(rec.wait[:, :, o], axis=1), atol=0.02)
    both = wa.join(rec, wa.take(rec, slice(0, 1)))
    assert both.on.shape[0] == both.setting[0].shape[0] == len(both.arrivals) == 3


def test_the_verdict_on_ordinary_days_for_a_simple_case():
    """Ten districts, three days each. On duty loses 1% against trials: passes. Ordinary loses 8%: fails W2 alone."""
    from experiments import ordinary_days as od

    times = {"nothing": 100.0, "reflex": 90.0, "usual belief": 85.0, "truth": 74.0, "trials": 75.0, "ordinary": 81.0, "on duty": 75.75}
    rows = [{"city": "mixed", "district": f"d{n}", "day": 10 * n + k, "controller": c, "J": J * (1 + n)} for n in range(10) for k in range(3) for c, J in times.items()]
    read = {k: [0.1, 0.5, 0.1, 0.2] for k in od.BELIEFS}
    out = od.verdict([{"hidden": [0.1 * n, 0.1 * n, 0.03 * n, 0.5], "read": {k: [0.1 * n, *v[1:]] for k, v in read.items()}, "misplaced": {"usual": 0.5}, "advice shown on duty": 3.0} for n in range(1, 5)], rows)
    assert out["on duty"] == {"W1": True, "W2": True, "W3": True, "pass": True}
    assert out["ordinary"] == {"W1": True, "W2": False, "W3": True, "pass": False}
    assert out["on duty against trials"][0] == pytest.approx(0.01)
    assert out["read back"]["trials"]["share"] == pytest.approx(1.0)
