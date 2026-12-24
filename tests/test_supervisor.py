"""The planner, the supervisor's knowledge and the closed loop
(docs/e4-supervisor.md)."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("ziglang")

from ripple_lab import days as dy  # noqa: E402
from ripple_lab import local_policy as lp  # noqa: E402
from ripple_lab import planner as pl  # noqa: E402
from ripple_lab import supervisor as sv  # noqa: E402
from ripple_lab import world_fast as wf  # noqa: E402
from ripple_lab.generators import grid  # noqa: E402
from ripple_lab.rollout import Setting  # noqa: E402


@pytest.fixture(scope="module")
def made():
    d = sv.District("grid-1", grid(1, 4, "route_choice"))
    day = dy.draw(np.random.default_rng(2), d.net, d.r.od, (1.0, 1.0), 1.0)
    return d, day


def test_a_day_keeps_each_origins_total(made):
    d, day = made
    np.testing.assert_allclose((d.r.od * day.split).sum(1), 1.0, rtol=1e-6)


def test_driving_in_steps_equals_one_run(made):
    """The closed loop without control is the plain run of the same day."""
    d, day = made
    out = sv.drive(d, day, sv.Nothing(d))
    n, P = d.n, dy.PERIODS
    s = Setting(dy.plant_level(day, d.dests, d.batch.dests), np.ones((n, P)), day.open_, np.zeros((n, P)), np.zeros((n, P)))
    c = d.batch.one(s)
    assert out.J == pytest.approx(float(c.tts[-1]), rel=1e-9)


def test_world_model_knows_the_day(made):
    """Told the whole day, the world model foresees the engine's J. Demand is
    below the level at which this grid locks: there the engine's own J jumps
    between 600 and 2,600 for 5% more or less demand."""
    d, _ = made
    day = dy.draw(np.random.default_rng(3), d.net, d.r.od, (0.9, 0.9), 0.0)
    guess = sv.Knowledge(d, day, "oracle").guess(0)
    one = np.ones((1, d.n, dy.PERIODS), np.float32)
    spent, _ = wf.rollout(guess.pre[0], guess.arrivals, (one, guess.open_, 0 * one, 0 * one))
    assert spent.sum() == pytest.approx(sv.drive(d, day, sv.Nothing(d)).J, rel=0.01)


def test_realistic_knowledge_does_not_peek(made):
    """Two days that agree so far give the same guesses, whatever follows."""
    d, day = made
    later = day.level.copy()
    later[:, 4:] *= 3
    note = {**day.note, "incident": {**day.note["incident"], "start": 9}}
    open_ = np.ones_like(day.open_)
    other = np.ones_like(day.open_)
    other[note["incident"]["link"], 9:] = 0.5
    a, b = (dy.Day(l, day.split, o, {**note, "incident": i}) for l, o, i in ((day.level, open_, None), (later, other, note["incident"])))
    out = []
    for x in (a, b):
        k = sv.Knowledge(d, x, "realistic", seed=3)
        for p in range(4):
            k.see(p, sv.Seen(np.ones(d.n), np.ones(d.n), np.zeros(len(d.net.origins)), day.level[:, max(p - 1, 0)]))
        out.append(k.guess(3))
    np.testing.assert_array_equal(out[0].arrivals, out[1].arrivals)
    np.testing.assert_array_equal(out[0].open_, out[1].open_)


def test_holds_on_a_quiet_day(made):
    d, _ = made
    day = dy.draw(np.random.default_rng(0), d.net, d.r.od, (0.3, 0.3), 0.0)
    s = sv.Supervisor(d, sv.Knowledge(d, day, seed=0), size=32, generations=2)
    out = sv.drive(d, day, s)
    assert all(x["hold"] for x in out.log)
    assert out.J == pytest.approx(sv.drive(d, day, sv.Nothing(d)).J, rel=1e-9)


def test_plans_respect_the_rules(made):
    d, _ = made
    rng = np.random.default_rng(0)
    singles = pl.choices(d.net, sv.KINDS, (18,))
    worth = {a: rng.normal() for a in singles}
    seen = []

    def score(plans):
        seen.extend(plans)
        return np.array([100 - sum(worth[a] for a in p) for p in plans])

    best, J, _ = pl.search(score, singles, rng, size=64, generations=5)
    assert J < 100 - max(worth.values())  # combinations beat the best single lever
    for p in seen:
        assert pl.valid(p) and len(p) <= 12 and sum(a.kind == "close" for a in p) <= 1


def test_uxsim_city_runs(made):
    pytest.importorskip("uxsim")
    d, day = made
    zero = sv.drive_uxsim(d, day, sv.Nothing(d))
    assert zero.left == pytest.approx(0, abs=5) and zero.J > 0
    # advice nobody follows changes nothing
    shout = sv.LocalRule(d, sv.lp.marginal(5.0))
    assert sv.drive_uxsim(d, day, shout, follow=0.0).J == pytest.approx(zero.J, rel=1e-9)


def test_slower_crossings_are_charged_and_foreseen(made):
    """UNsim does not simulate the longer drive under a limit: both the
    outcome and the world model add it (docs/speed-limits-unsim.md)."""
    d, _ = made
    day = dy.draw(np.random.default_rng(3), d.net, d.r.od, (0.5, 0.5), 0.0)
    limited = [pl.Action("speed", int(i), 30.0, 18) for i in d.net.inner[:10]]

    class Limits:
        def decide(self, p, seen):
            x = sv._idle(d.n)
            pl.apply(d.net, [y[:, None] for y in x], 0, limited)
            return x

    out, zero = sv.drive(d, day, Limits()), sv.drive(d, day, sv.Nothing(d))
    entered = 0
    c = d.batch.one(Setting(dy.plant_level(day, d.dests, d.batch.dests), *(np.asarray(x) for x in out.applied[1:])))
    for a in limited:
        entered += float(c.arr[-1][a.link]) * d.net.slower_h(a.link, 30.0)
    assert entered > 0 and out.slower == pytest.approx(entered, rel=1e-6)
    guess = sv.Knowledge(d, day, "oracle").guess(0)
    s = [np.ones((2, d.n, 18), np.float32), np.repeat(guess.open_.astype(np.float32), 2, 0)] + [np.zeros((2, d.n, 18), np.float32) for _ in range(3)]
    pl.apply(d.net, [x[1] for x in s], 0, limited)
    spent = wf.rollout(guess.pre[0], guess.arrivals, s)[0].sum(1)
    assert spent[1] - spent[0] == pytest.approx(out.J - zero.J, rel=0.05)


def test_sensors_err_alike_for_every_controller():
    on, left, queue, came = np.full(50, 10.0), np.full(50, 5.0), np.full(9, 3.0), np.full(9, 20.0)
    a, b, exact = sv.Sensors(4), sv.Sensors(4), sv.Sensors(4, exact=True)
    for step in range(3):
        x, y, z = (s(on, left * (step + 1), queue, came) for s in (a, b, exact))
        for u, v in zip(x, y):
            np.testing.assert_array_equal(u, v)
        np.testing.assert_array_equal(z.on, on)
    assert 0.03 < np.std(np.log(x.on / on)) < 0.2 and (x.left > 0).all()


def test_a_share_of_drivers_keeps_its_way(made):
    """Nearly all drivers looking again is the plain engine; if nearly none do,
    advice given after the start changes almost nothing."""
    d, _ = made
    day = dy.draw(np.random.default_rng(3), d.net, d.r.od, (0.9, 0.9), 0.0)
    plain = sv.drive(d, day, sv.Nothing(d)).J
    all_ = sv.District("grid-1", d.sc, switch=1 - 1e-9)
    assert sv.drive(all_, day, sv.Nothing(all_)).J == pytest.approx(plain, rel=1e-5)
    none = sv.District("grid-1", d.sc, switch=1e-9)
    push = lp.line(ahead=5.0, always=1.0)
    a, b = (sv.drive(none, day, c).J for c in (sv.Nothing(none), sv.LocalRule(none, push)))
    assert a == pytest.approx(b, rel=1e-5)
    assert sv.drive(d, day, sv.LocalRule(d, push)).J != pytest.approx(plain, rel=1e-5)


def test_world_model_with_drivers_who_keep_their_way(made):
    """Nearly everyone looking again is everyone; with 30% the world model
    still foresees the engine's J, under advice that moves drivers."""
    d, _ = made
    day = dy.draw(np.random.default_rng(3), d.net, d.r.od, (0.9, 0.9), 0.0)
    guess = sv.Knowledge(d, day, "oracle").guess(0)
    one = np.ones((1, d.n, dy.PERIODS), np.float32)
    w = lp.line(ahead=5.0, always=1.0)[None]
    J = lambda share: float(wf.rollout({**guess.pre[0], "share": share}, guess.arrivals, (one, guess.open_, 0 * one, 0 * one),  # noqa: E731
                                       policy=w, start=sv.START)[0].sum())
    assert J(1 - 1e-7) == pytest.approx(J(1.0), rel=1e-4)
    wf._own.room.fill(255)  # leftovers of another run: not a number
    assert np.isfinite(J(0.3))
    some = sv.District("grid-1", d.sc, switch=0.3)
    seen = sv.drive(some, day, sv.LocalRule(some, w[0]))
    assert J(0.3) == pytest.approx(seen.J, rel=0.02)
    assert abs(J(0.3) / J(1.0) - 1) > 0.02


def test_doubt_about_drivers_changes_nothing_else(made):
    d, day = made
    a, b = (sv.Knowledge(d, day, days=4, drivers=x) for x in (1.0, 0.1))
    assert [x.get("share", 1.0) for x in a.nets] == [1.0] * 4
    shares = [x.get("share", 1.0) for x in b.nets]
    assert shares[0] == 1.0 and all(0.1 <= x < 1 for x in shares[1:])
    for x, y in zip(a.nets, b.nets):
        np.testing.assert_array_equal(x["cap"], y["cap"])
    c = [sv.Supervisor(d, k, size=16, generations=1, most=2, kinds=("advice",)) for k in (a, b)]
    zero = np.zeros(len(d.net.origins))
    for p in range(2):
        for x in c:
            x.decide(p, sv.Seen(np.zeros(d.n), np.zeros(d.n), zero, zero))
    assert np.isfinite(c[1].log[0]["to_spend"])


HIDDEN = {"drivers who look again": dict(switch=0.1), "advice followed": dict(follow=0.2), "junction priority": dict(major=0.95)}


@pytest.mark.parametrize("hides", HIDDEN.values(), ids=HIDDEN)
def test_told_the_truth_it_foresees_the_city(made, hides):
    """E7, step 1: with what the city hides, the world model foresees the engine's
    J under advice, and with the usual belief it does not. Streets of uneven length:
    on a regular grid routes tie, and rounding decides where everybody goes."""
    rng = np.random.default_rng(0)
    sc = {**made[0].sc, "link": [{**l, "length": l["length"] * rng.uniform(1, 1.4)} for l in made[0].sc["link"]]}
    d = sv.District("uneven", sc, **hides)
    rule, one = lp.line(ahead=0.5), np.ones((1, d.n, dy.PERIODS), np.float32)
    off = []
    for seed in (3, 5, 6, 7, 8):
        day = dy.draw(np.random.default_rng(seed), d.net, d.r.od, (1.0, 1.0), 0.0)
        guide = sv.LocalRule(d, rule)
        guide.know = SimpleNamespace(oracle=True)  # reads the exact counts, as the world model does
        city = sv.drive(d, day, guide).J
        a, own = d.arrivals(day.level)[None], np.ascontiguousarray(d.r.od * day.split, np.float32)
        off.append([wf.rollout({**x, "od": own}, a, (one, one, 0 * one, 0 * one), policy=rule[None], start=sv.START)[0].sum() / city - 1
                    for x in (d.truth(), d.pre)])
    told, usual = np.abs(off).T
    # the median: now and then one near-tie between routes falls the other way for a day
    assert np.median(told) < 0.01 and usual.mean() > 1.5 * told.mean(), off


def test_nothing_hidden_is_the_usual_belief(made):
    d, day = made
    one = np.ones((1, d.n, dy.PERIODS), np.float32)
    J = [wf.rollout(x, d.arrivals(day.level)[None], (one, one, 0 * one, 0 * one))[0] for x in (d.truth(), d.pre)]
    np.testing.assert_array_equal(*J)


def test_a_told_planner_differs_in_nothing_else(made):
    d = sv.District("grid-1", made[0].sc, drop=0.3)
    usual, told = (sv.Knowledge(d, made[1], days=4, told=x) for x in (False, True))
    assert [x["drop"] for x in told.nets] == [0.3] * 4
    assert all(x.get("drop", 0.1) <= 0.2 for x in usual.nets)
    for x, y in zip(usual.nets, told.nets):
        np.testing.assert_array_equal(x["cap"], y["cap"])
        np.testing.assert_array_equal(x["wave"], y["wave"])


def merge(drop):
    """Two roads into one, each able to fill it: network, and vehicles through
    the junction from each road under steady arrivals per step."""
    from ripple_lab import world_core as wc
    from ripple_lab import world_model as wm

    road = lambda a, b: {"link_id": a + b, "from_node_id": a, "to_node_id": b, "length": 1.0, "lanes": 1, "capacity": 1800,  # noqa: E731
                         "free_speed": 50, "rpl_jam_density": 150}
    sc = {"link": [road("a", "m"), road("b", "m"), road("m", "z")], "demand": [{"origin_node_id": o, "destination_node_id": "z"} for o in "ab"]}
    g = wc.graph(sc, [0, 1], [2, 2], drop=drop)
    kc = np.full(3, 36.0, np.float32)
    r = wm.Routes(2 * kc, kc, kc, np.array([[0], [0], [1]], np.float32), np.ones((2, 1), np.float32))
    pre, one = {**wf.prepare(g, r), "drop": drop}, np.ones((1, 3, dy.PERIODS), np.float32)

    def through(per_step, right=None):
        a = np.tile(np.array(per_step, np.float32), (1, 60 * dy.PERIODS, 1))
        _, on, line = wf.rollout(wf.told(pre, right=right), a, (one, one, 0 * one, 0 * one), lines=True)
        return a.sum(1)[0] - on[0][:2] - line[0]  # the queues only grow here: the longest is the last

    return through


def test_right_of_way_at_a_merge():
    """Full roads share the way out by their rights; what one leaves goes to the other."""
    through = merge(0.0)
    x, y = through((3.0, 3.0))
    assert x == pytest.approx(y, rel=0.03)
    x, y = through((3.0, 3.0), [19.0, 1.0, 1.0])
    assert x / y == pytest.approx(19, rel=0.1)
    x, y = through((0.5, 3.0), [19.0, 1.0, 1.0])
    assert x == pytest.approx(0.5 * 1080, rel=0.05) and x + y == pytest.approx(2.5 * 1080, rel=0.05)


@pytest.mark.parametrize("drop", (0.1, 0.3))
def test_a_queue_discharges_at_the_dropped_rate(drop):
    assert sum(merge(drop)((3.0, 3.0))) == pytest.approx((1 - drop) * 2.5 * 1080, rel=0.05)


@pytest.mark.parametrize("risk, acts", [("gain", False), ("cost", True)])
def test_waiting_has_a_risk_of_its_own(made, risk, acts):
    """Doing nothing costs 5,000 in every guess; a plan costs 1,000, but 5,200 in the worst three
    of twelve. Judged by its gain in the worst guesses it is refused, by its cost it is taken."""
    d, day = made

    class Made(sv.Supervisor):
        def cost(self, guess, p, plans, days):
            J = np.array([[5000.0 if not x or k in (2, 5, 9) and x else 1000.0 for k in days] for x in plans])
            J += np.array([[200.0 if x and k in (2, 5, 9) else 0.0 for k in days] for x in plans])
            return J, np.zeros((len(plans), len(days), len(d.net.origins)))

    c = Made(d, sv.Knowledge(d, day, seed=0), size=8, generations=1, risk=risk)
    seen = sv.Seen(np.ones(d.n), np.ones(d.n), np.zeros(len(d.net.origins)), np.ones(len(d.net.origins)))
    for p in range(sv.START + 1):
        c.decide(p, seen)
    assert bool(c.plan) == acts
