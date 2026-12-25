"""The network supervisor (roadmap L4 and L5): every five minutes, plan with the
world model, check the plan on a spread of possible days, then act or HOLD.

* :class:`Knowledge`: what a controller may know of a day. ``oracle``: the day
  itself. ``realistic``: entry counts so far, incident reports, and the
  historical demand pattern; the rest is guessed, several times over.
* :class:`Supervisor`: the planner over the local rule. At each decision the
  world model replays the day so far with the settings really applied, screens
  every lever, breeds combinations, and keeps the best few. Those are compared
  with the present plan and with doing nothing on all guessed days.
* The feedback baselines: perimeter gating, speed limits, and the local rule
  (:mod:`ripple_lab.local_policy`) on its own.
* :func:`drive`: a controller on the engine (UNsim), which plays the city.

Every controller has ``decide(p, seen)`` and returns the settings (gate, open_,
shut, advice) and the hours each vehicle entering a link loses to a speed limit,
each (links,), for the period that begins."""

from __future__ import annotations

import time
from typing import NamedTuple

import numpy as np

from . import days as dy
from . import local_policy as lp
from . import planner as pl
from . import settings as st
from . import world_data as data
from . import world_fast as wf
from .generators import fastest_kmh
from .rollout import Batch, Setting, right_of_way

START = 1  # controllers act from minute 5
KINDS = ("gate", "speed", "lane", "close", "advice")


class Seen(NamedTuple):
    """Measured at the start of a period."""

    on: np.ndarray  # (links,) vehicles on each link
    left: np.ndarray  # (links,) cumulative vehicles that left it
    queue: np.ndarray  # (origins,) vehicles waiting to enter
    came: np.ndarray  # (origins,) vehicles that arrived in the period before


class Sensors:
    """What is measured of the city: vehicles on links and waiting with 10%
    noise, vehicles leaving links and arriving at entries with 5%, all
    log-normal. The noise is a function of the seed, so every controller of a
    day reads the same errors. ``exact``: no noise."""

    ON, FLOW = 0.10, 0.05

    def __init__(self, seed: int, exact: bool = False):
        self.rng, self.exact, self.left, self.last = np.random.default_rng([seed, 5]), exact, 0.0, 0.0

    def __call__(self, on, left, queue, came) -> Seen:
        off = [np.exp(self.rng.normal(0, z, len(x))) for x, z in ((on, self.ON), (left, self.FLOW), (queue, self.ON), (came, self.FLOW))]
        if self.exact:
            return Seen(on, left, queue, came)
        self.left, self.last = self.left + (left - self.last) * off[1], left
        return Seen(on * off[0], self.left, queue * off[2], came * off[3])


def longer(sc: dict, drop: float) -> dict:
    """The scenario with its shortest links made as long as the engine's step
    needs under this capacity drop: a stronger one makes jams' edges faster."""
    least = lambda l: fastest_kmh(float(l["free_speed"]), float(l["capacity"]), float(l["rpl_jam_density"]), drop) * 5 / 3600 * (1 + 1e-6)  # noqa: E731
    return {**sc, "link": [{**l, "length": max(float(l["length"]), least(l))} for l in sc["link"]]}


class District:
    """What is known of a network before any day begins."""

    def __init__(self, name: str, sc: dict | None = None, major: float | None = None, switch: float = 1.0,
                 follow: float = 1.0, drop: float | None = None):
        # what the city hides: its junction priority, the share of drivers who look again, how much
        # advice they take into account, its capacity drop. Only :meth:`truth` tells a planner
        self.major, self.switch, self.follow, self.drop = major, switch, follow, drop
        self.name, self.sc = name, sc if sc is not None else data.scenario(name)
        if drop is not None:
            self.sc = longer(self.sc, drop)
        self.net = st.Network(self.sc)
        self.g, self.r = data.graph(self.sc)
        self.usual = data.arrivals(self.sc, np.ones((1, len(self.net.origins), dy.PERIODS)), horizon_s=dy.HORIZON_S)[0]
        self.dests = dy.destinations(self.sc)
        self.pre = wf.prepare(self.g, self.r)
        self.n = len(self.net.links)
        self._batch = None

    @property
    def batch(self) -> Batch:
        if self._batch is None:
            sc = self.sc if self.drop is None else {**self.sc, "physics": {**self.sc["physics"], "capacity_drop": self.drop}}
            self._batch = Batch(sc, horizon_s=dy.HORIZON_S, major=self.major, switch=self.switch)
        return self._batch

    def truth(self) -> dict:
        """The network as the predictor takes it, with nothing hidden."""
        g = self.g if self.drop is None else data.graph(self.sc, drop=self.drop)[0]
        pre = wf.told(wf.prepare(g, self.r), self.switch, self.follow, None if self.major is None else right_of_way(self.sc, self.major))
        return pre if self.drop is None else {**pre, "drop": self.drop}

    def arrivals(self, level) -> np.ndarray:
        """(steps, origins) for (origins, periods) demand levels."""
        return (self.usual * np.repeat(level, 60, axis=1).T).astype(np.float32)


# ---------------------------------------------------------------- knowledge
class Guess(NamedTuple):
    """Possible days, as the world model takes them."""

    arrivals: np.ndarray  # (days, steps, origins)
    open_: np.ndarray  # (days, links, periods)
    pre: list  # per day, the network: the trip pattern believed in, the physics doubted
    seen: tuple | None = None  # measured vehicles on links and waiting, per period so far


class Knowledge:
    """``counts``: demand is counted at the entries (else only the historical
    pattern is known). ``reports``: incidents are reported, five minutes late
    and without their end. ``pattern``: the day's trip pattern is known.
    ``drivers``: every guess but the first has its own share of drivers who look
    at the times again every period, from this least share to all of them
    (log-uniform); at 1 the planner believes that all of them do. ``told``: every
    guess holds what the city hides (:meth:`District.truth`)."""

    LEVEL_NOISE, PERIOD_NOISE = 0.10, 0.10

    def __init__(self, district: District, day: dy.Day, mode: str = "realistic", days: int = 12, seed: int = 0,
                 counts: bool = True, reports: bool = True, occupancy: bool = True, pattern: bool = False,
                 doubt: float = 0.2, drivers: float = 1.0, told: bool = False):
        self.d, self.day, self.oracle, self.days = district, day, mode == "oracle", 1 if mode == "oracle" else days
        self.counts, self.reports, self.occupancy = counts, reports, occupancy and not self.oracle
        self.on, self.wait, self.doubt = [], [], doubt
        self.rng = np.random.default_rng([seed, 7])
        pattern = pattern or self.oracle
        self.pre = district.truth() if told else district.pre
        if pattern:
            self.pre = {**self.pre, "od": np.ascontiguousarray(district.r.od * day.split, np.float32)}
        # the first guess trusts the world model's physics, the others do not
        self.nets = [self.pre] + [wf.doubted(self.pre, self.rng, doubt) if doubt else self.pre for _ in range(self.days - 1)]
        if told and district.drop is not None:
            self.nets = [{**x, "drop": district.drop} for x in self.nets]
        if drivers < 1:
            own = np.random.default_rng([seed, 13])  # leaves the other draws as they were
            self.nets = [self.nets[0]] + [{**x, "share": float(np.exp(own.uniform(np.log(drivers), 0)))} for x in self.nets[1:]]
        self.ratio = []  # measured / usual arrivals, per past period

    def see(self, p: int, seen: Seen) -> None:
        self.on.append(seen.on)
        self.wait.append(seen.queue)
        if p > 0:
            usual = self.d.usual[60 * (p - 1):60 * p].sum(0)
            self.ratio.append(np.where(usual > 1e-6, seen.came / np.maximum(usual, 1e-6), np.nan))

    def guess(self, p: int) -> Guess:
        d, K = self.d, self.days
        if self.oracle:
            return Guess(d.arrivals(self.day.level)[None], self.day.open_[None], self.nets)
        seen = (np.array(self.on), np.array(self.wait)) if self.occupancy and p > 0 else None
        O, P = len(d.net.origins), dy.PERIODS
        level = np.ones((K, O, P))
        rng = self.rng
        if self.counts and self.ratio:
            past = np.array(self.ratio).T  # (origins, p)
            known = np.where(np.isnan(past), 1.0, past)
            level[:, :, :p] = known
            recent = known[:, max(0, p - 3):p].mean(1)
            level[:, :, p:] = recent[None, :, None] * np.exp(rng.normal(0, self.LEVEL_NOISE, (K, O, 1)))
            level[:, :, p:] *= np.exp(rng.normal(0, self.PERIOD_NOISE, (K, O, P - p)))
        else:
            level *= np.exp(rng.normal(0, 0.2, (K, 1, 1))) * np.exp(rng.normal(0, 0.2, (K, O, 1)))
        open_ = np.ones((K, d.n, P))
        inc = self.day.note["incident"]
        if inc and self.reports and p > inc["start"]:  # reported a period after it begins
            i, a, full = inc["link"], inc["start"], self.day.open_[inc["link"]]
            for k in range(K):
                if p > a + inc["periods"]:  # its end is reported a period late, too
                    open_[k, i] = full
                else:
                    lasts = rng.choice([x for x in range(2, 7) if a + x >= p] or [6])
                    open_[k, i, a:a + int(lasts)] = inc["open"]
        return Guess(np.stack([d.arrivals(x) for x in level]), open_, self.nets, seen)


# ---------------------------------------------------------------- the supervisor
class Supervisor:
    """``kinds``: levers it may use. ``rule``: weights of the local rule it may
    switch on underneath its own actions, or None (:mod:`local_policy`).

    A plan is accepted when, against doing nothing, its mean gain over the
    guessed days is above ``margin`` (max of vehicle-hours and a share of the
    time still to be spent) and the mean of its worst quarter of days is a gain
    too. Otherwise HOLD: nothing is done. A running plan is only replaced by one
    better by a quarter of the margin. With ``trust="rule"`` the local rule alone
    needs only not to lose clearly, and any other plan must beat it by a full
    margin: a feedback rule corrects itself where the world model errs. Plans may not let the queue at any entry
    grow longer, on average over the guesses, than ``line`` vehicles beyond its
    longest without action. With ``patience`` a running plan goes on while it still
    gains on average and does not lose clearly in the worst quarter.

    With ``risk="cost"`` doing nothing has no such privilege. Every plan, nothing
    included, is judged by its own cost: half the mean over the guesses, half the mean
    of its worst quarter. What runs now, a plan or nothing, goes on unless another is
    better by the margin; waiting is a plan with a risk of its own."""

    def __init__(self, district: District, knowledge: Knowledge, kinds=KINDS, rule=None, seed: int = 0,
                 screen_days: int = 3, size: int = 128, generations: int = 6, most: int = 12, line: float = 30.0,
                 margin: tuple = (2.0, 0.01), trust: str = "rule", patience: bool = True, threads: int | None = None, risk: str = "gain"):
        self.risk = risk
        self.d, self.know, self.kinds, self.rule = district, knowledge, kinds, rule
        self.rng = np.random.default_rng([seed, 11])
        self.margin, self.trust, self.patience = margin, trust, patience
        self.screen_days, self.size, self.generations, self.most, self.line, self.threads = screen_days, size, generations, most, line, threads
        n, P = district.n, dy.PERIODS
        self.done = [np.ones((n, P), np.float32), np.ones((n, P), np.float32), np.zeros((n, P), np.float32), np.zeros((n, P), np.float32),
                     np.zeros((n, P), np.float32)]
        self.plan = ()
        self.act = lp.Rule(district.g, district.r, rule, START) if rule is not None else None
        self.singles = pl.choices(district.net, kinds, (P,)) + ([pl.Action("rule", -1, 1.0, P)] if rule is not None else [])
        self.log = []

    def cost(self, guess: Guess, p: int, plans, days):
        """Vehicle-hours from period p on, (plans, days), and the longest
        queue at each entry (plans, days, origins)."""
        d = self.d
        J, line = np.empty((len(plans), len(days))), np.empty((len(plans), len(days), len(d.net.origins)))
        for q, k in enumerate(days):
            for c in range(0, len(plans), 512):
                part = plans[c:c + 512]
                # settings applied so far; from p on, the plan. open_ carries the incident too
                base = [self.done[0], np.minimum(self.done[1], guess.open_[k]).astype(np.float32), self.done[2], self.done[3], self.done[4]]
                s = [np.repeat(x[None], len(part), axis=0) for x in base]
                w = None if self.rule is None else np.zeros((len(part), len(self.rule)), np.float32)
                for i, plan in enumerate(part):
                    pl.apply(d.net, [x[i] for x in s], p, plan)
                    if any(a.kind == "rule" for a in plan):
                        w[i] = self.rule
                spent, _, longest = wf.rollout(guess.pre[k], guess.arrivals[k:k + 1], s, policy=w, start=p, lines=True, threads=self.threads,
                                               seen=guess.seen, shared=p, said=self.act.said if self.act else None)
                J[c:c + 512, q], line[c:c + 512, q] = spent[:, 5 * p:].sum(1), longest
        return J, line

    def decide(self, p: int, seen: Seen):
        t0 = time.perf_counter()
        self.know.see(p, seen)
        now, guess = _idle(self.d.n), self.know.guess(p)
        if p < START:
            if self.act:
                self.act(seen.on, seen.left, guess.open_[0][:, p])
            return now
        K = len(guess.arrivals)
        pool = {}

        def score(plans, days=tuple(range(min(self.screen_days, K)))):
            J, line = self.cost(guess, p, plans, days)  # the first plan is to do nothing
            usual = pool.setdefault(("line", days), line[0])
            J = np.where((line - usual).mean(1).max(1) > self.line, np.inf, J.mean(1))
            if len(days) == min(self.screen_days, K):
                pool.update(zip(plans, J))
            return J

        pl.search(score, self.singles, self.rng, start=(self.plan,) if self.plan else (), screen=(lambda x: score(x, (0,))) if K > 1 else None,
                  size=self.size, generations=self.generations, most=self.most)
        found = sorted((x for x in pool.items() if x[0][:1] != ("line",)), key=lambda x: x[1])[:16]
        final = [(), self.plan, *(a for a, _ in found)] + ([(self.singles[-1],)] if self.rule is not None else [])
        J, line = self.cost(guess, p, final, list(range(K)))
        J = np.where(((line - line[0]).mean(1).max(1) > self.line)[:, None], np.inf, J)
        gain = J[0] - J  # (plans, days)
        tail = max(1, K // 4)
        worst = np.sort(gain, axis=1)[:, :tail].mean(1)
        margin = max(self.margin[0], self.margin[1] * J[0].mean())
        value = np.minimum(gain.mean(1), gain.mean(1) * 0.5 + worst * 0.5)
        ok = (gain.mean(1) > margin) & (worst > 0)
        if self.plan and self.patience:
            ok[1] |= (gain.mean(1)[1] > 0) & (worst[1] > -margin)
        alone = [k for k, x in enumerate(final) if [a.kind for a in x] == ["rule"]]
        if self.trust == "rule" and self.rule is not None:
            ok[alone] |= (gain.mean(1)[alone] > -margin / 2) & (worst[alone] > -2 * margin)
        best = int(np.argmax(np.where(ok, value, -np.inf))) if ok.any() else 0
        if self.trust == "rule" and alone and ok[alone[0]] and value[best] < value[alone[0]] + margin:
            best = alone[0]  # a plan must beat the local rule clearly
        elif ok[1] and value[best] < value[1] + 0.25 * margin:
            best = 1
        if self.risk == "cost":
            bad = 0.5 * J.mean(1) + 0.5 * np.sort(J, axis=1)[:, -tail:].mean(1)
            best = int(np.argmin(bad))
            if not bad[best] < bad[1] - margin:  # final[1] is what runs now
                best = 1
            ok = np.array([bool(final[best])])
        self.plan = final[best] if ok.any() else ()
        rule_on = any(a.kind == "rule" for a in self.plan)
        block = [x[:, None] for x in now]
        pl.apply(self.d.net, block, 0, self.plan)
        local = self.act(seen.on, seen.left, np.minimum(now[1], guess.open_[0][:, p])) if self.act else None
        if self.act and not rule_on:
            self.act.said[:] = 0  # nothing was shown
        if rule_on:  # as in the world model: advice adds up, the tighter gate counts
            now[3] += local[0]
            now[0][:] = np.minimum(now[0], local[1])
        for x, y in zip(self.done, now):
            x[:, p] = y
        self.log.append({"period": p, "hold": not ok.any(), "actions": [tuple(a) for a in self.plan],
                         "expected_gain": float(gain[best].mean()) if ok.any() else 0.0, "to_spend": float(J[0].mean()),
                         "seconds": time.perf_counter() - t0})
        return now


# ---------------------------------------------------------------- feedback baselines
def _idle(n):
    return [np.ones(n), np.ones(n), np.zeros(n), np.zeros(n), np.zeros(n)]


class Nothing:
    def __init__(self, district):
        self.n = district.n

    def decide(self, p, seen):
        return _idle(self.n)


class LocalRule:
    """The learned local rule on its own."""

    def __init__(self, district: District, weights):
        self.d, self.rule = district, lp.Rule(district.g, district.r, weights, START)

    def decide(self, p, seen):
        now = _idle(self.d.n)
        now[3], now[0] = self.rule(seen.on, seen.left, np.ones(self.d.n))
        return now


class Perimeter:
    """Proportional-integral gating of all entries (Keyvan-Ekbatani et al.,
    2012): the allowed inflow follows the vehicles inside, n, towards the
    set point n*. In shares of the entries' capacity, with n in shares of n*:
    q(k) = q(k-1) - kp (n(k) - n(k-1)) + ki (1 - n(k))."""

    LEAST = 0.2

    def __init__(self, district: District, target: float, kp: float = 1.0, ki: float = 0.25):
        self.d, self.target, self.kp, self.ki = district, target, kp, ki
        self.q, self.last = 1.0, None

    def decide(self, p, seen):
        n = seen.on[self.d.net.inner].sum() / self.target
        now = _idle(self.d.n)
        if self.last is not None and p >= START:
            self.q = float(np.clip(self.q - self.kp * (n - self.last) + self.ki * (1 - n), self.LEAST, 1.0))
            now[0][self.d.net.gates] = self.q
        self.last = n
        return now


class SpeedLimits:
    """Feedback speed limits: every inner link slows its drivers while a link
    ahead is fuller than ``occupancy`` of its storage, by integral action, in
    steps of 10 km/h and not below ``least``."""

    def __init__(self, district: District, occupancy: float = 0.4, gain: float = 1.0, least: float = 20.0):
        self.d, self.occ, self.gain, self.least = district, occupancy, gain, least
        self.b = np.ones(district.n)

    def decide(self, p, seen):
        d = self.d
        full = seen.on / d.g.store
        ahead = np.zeros(d.n)
        np.maximum.at(ahead, d.g.mi, full[d.g.mj])
        self.b = np.clip(self.b + self.gain * (self.occ - ahead), 0.0, 1.0)
        now = _idle(d.n)
        if p >= START:
            i = d.net.inner
            v = np.maximum(self.least, np.round(self.b[i] * d.net.u[i] / 10) * 10)
            slow = v < d.net.u[i]
            now[1][i[slow]] = d.net.speed_factor(i[slow], v[slow])
            now[4][i[slow]] = d.net.slower_h(i[slow], v[slow])
        return now


# ---------------------------------------------------------------- the city
class Outcome(NamedTuple):
    J: float  # vehicle-hours over the day, waiting to enter and slower crossings under limits included
    slower: float  # of which the slower crossings, which neither engine simulates here
    left: float  # vehicles still on links or waiting at the end
    line: np.ndarray  # (origins,) longest queue at each entry, vehicles
    per_minute: np.ndarray
    applied: Setting
    log: list
    seconds: float
    last: Seen | None = None  # measured when the day is over


def drive(district: District, day: dy.Day, controller, follow: float | None = None, seed: int = 0) -> Outcome:
    """One day on UNsim under a controller. ``follow``: how much of the shown
    advice drivers take into their route choice (default: the district's)."""
    follow = district.follow if follow is None else follow
    b, n, P = district.batch, district.n, dy.PERIODS
    level = dy.plant_level(day, district.dests, b.dests)
    done = [np.ones((n, P)), np.array(day.open_), np.zeros((n, P)), np.zeros((n, P))]
    state = b.begin()
    came = np.array([district.arrivals(day.level)[60 * p:60 * (p + 1)].sum(0) for p in range(P)])
    on, left, queue = np.zeros(n), np.zeros(n), np.zeros(len(b.origins))
    minutes, line, t, slower, before = [], np.zeros(len(b.origins)), 0.0, 0.0, np.zeros(n)
    sensors = Sensors(seed, getattr(getattr(controller, "know", None), "oracle", False))
    for p in range(P):
        t0 = time.perf_counter()
        gate, open_, shut, advice, slow = controller.decide(p, sensors(on, left, queue, came[p - 1] if p else np.zeros(len(queue))))
        t += time.perf_counter() - t0
        done[0][:, p], done[2][:, p], done[3][:, p] = gate, shut, follow * advice
        done[1][:, p] = np.minimum(done[1][:, p], open_)
        s = Setting(level, *done)
        state, rec = b.advance(state, s, p)
        on, left, queue = np.array(rec.arr[-1] - rec.dep[-1]), np.array(rec.dep[-1]), np.array(rec.queue[-1])
        line = np.maximum(line, np.array(rec.queue).max(0))
        slower += float(((on + left - before) * slow).sum())  # on + left: cumulative vehicles that entered
        before = on + left
        minutes.append(np.array(rec.tts)[1::2])
    total = np.concatenate(minutes)
    return Outcome(float(total[-1]) + slower, slower, float(on.sum() + queue.sum()), line, np.diff(total, prepend=0.0),
                   Setting(level, *done), getattr(controller, "log", []), t, sensors(on, left, queue, came[-1]))


def drive_uxsim(district: District, day: dy.Day, controller, follow: float | None = None, seed: int = 0) -> Outcome:
    """The same day on UXsim (platoons of five, no capacity drop): a city whose
    physics the planner does not share. Speed
    limits act as in UNsim: less capacity, the slower crossing charged."""
    from .engine_uxsim import UxsimEngine, _advance, _upto

    d, n, P = district, district.n, dy.PERIODS
    if d.major is not None or d.drop is not None:
        raise ValueError("junction priority and capacity drop are hidden on UNsim only")
    follow = d.follow if follow is None else follow
    u = UxsimEngine(d.sc, deltan=5, demand_dt_s=5.0, ignore_capacity_drop=True, horizon_s=dy.HORIZON_S)
    u.duo_weight = d.switch
    level = {(o, k): day.level[i] * day.split[i, j] for i, o in enumerate(d.net.origins) for j, k in enumerate(d.dests)}
    u.od = [(o, k, rate * np.repeat(level[o, k], 60)[:len(rate)]) for o, k, rate in u.od]
    u._platoons = u._make_platoons()
    W = u.world()
    names = [pc.name for pc in u.e.all_pieces]
    by_name = {lk.name: lk for lk in W.LINKS}
    link = [by_name[x] for x in names]
    cap = np.array([u._open_capacity(pc) for pc in u.e.all_pieces])  # veh/s
    own = np.array([pc.lanes * pc.lane_capacity for pc in u.e.all_pieces]) / 3600
    done = [np.ones((n, P)), np.array(day.open_), np.zeros((n, P)), np.zeros((n, P))]
    marks = [int(round(300 * p / u.dt)) for p in range(P)] + [u.tsize]
    born = {o: np.sort([int(v.departure_time) for v in W.VEHICLES.values() if v.orig.name == o]) for o in d.net.origins}
    entry = {o: int(next(i for i in d.net.gates if d.sc["link"][i]["from_node_id"] == o)) for o in d.net.origins}
    on, left, queue, came = np.zeros(n), np.zeros(n), np.zeros(len(born)), np.zeros(len(born))
    line, t, slower, before = np.zeros(len(born)), 0.0, 0.0, np.zeros(n)
    sensors = Sensors(seed, getattr(getattr(controller, "know", None), "oracle", False))
    for p in range(P):
        t0 = time.perf_counter()
        gate, open_, shut, advice, slow = controller.decide(p, sensors(on, left, queue, came))
        t += time.perf_counter() - t0
        done[0][:, p], done[2][:, p], done[3][:, p] = gate, shut, follow * advice
        done[1][:, p] = np.minimum(done[1][:, p], open_)
        for i, lk in enumerate(link):
            part = done[1][i, p]
            most = own[i] * part if part < 1 else cap[i]
            lk.capacity_in = 0.0 if done[2][i, p] > 0.5 else most
            lk.capacity_out = min(most, own[i] * gate[i]) if gate[i] < 1 else most
            lk.route_choice_penalty = float(done[3][i, p] + 3600.0 * done[2][i, p])
        if p == P - 1:
            W.exec_simulation()
        else:
            _advance(W, marks[p + 1] - marks[p])
        k = marks[p + 1]
        arr = np.array([_upto(lk.cum_arrival, k)[-1] for lk in link])
        left = np.array([_upto(lk.cum_departure, k)[-1] for lk in link])
        on = arr - left
        slower += float(((arr - before) * slow).sum())
        before = arr
        total = np.array([u.deltan * np.searchsorted(born[o], k) for o in born], float)
        came = total - np.array([u.deltan * np.searchsorted(born[o], marks[p]) for o in born], float)
        queue = np.maximum(total - arr[[entry[o] for o in born]], 0)
        line = np.maximum(line, queue)
    run = u._collect(W, 0.0, [])
    inside = (run.arr - run.dep).sum(0)
    waiting = sum(np.maximum(run.generated[o] - run.arr[entry[o]], 0) for o in born)
    spent = np.cumsum(inside + waiting) * u.dt / 3600
    at = np.minimum(np.round(np.arange(1, 5 * P + 1) * 60 / u.dt).astype(int), len(spent)) - 1
    return Outcome(float(spent[-1]) + slower, slower, float(inside[-1] + waiting[-1]), line, np.diff(spent[at], prepend=0.0),
                   Setting(day.level, *done), getattr(controller, "log", []), t)
