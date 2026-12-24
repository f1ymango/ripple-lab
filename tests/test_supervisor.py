"""The planner, the supervisor's knowledge and the closed loop
(docs/e4-supervisor.md)."""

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
