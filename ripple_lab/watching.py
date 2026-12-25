"""Learning how a city behaves by watching it (docs/understanding-plan.md, step 2).

A city hides four things (:class:`Hidden`). A day in it, with random actions, leaves a noisy
:class:`Record`: vehicles on every link and vehicles that left it, every five minutes. A belief is
judged by how it foresees the days watched, from what was measured: five minutes ahead,
link by link in units of the noise, and thirty minutes ahead, as the share of all vehicles that it
misplaces. Five minutes alone mislead: where a day's trips differ from the usual ones, which
the watcher does not know, the best explanation is a wrong capacity drop."""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import numpy as np

from . import days as dy
from . import settings as st
from . import world_core as wc
from . import world_data as data
from . import world_fast as wf
from .rollout import Setting, right_of_way

P = dy.PERIODS
ON, FLOW = 0.10, 0.05  # noise of the measurements, as supervisor.Sensors
USUAL = dict(share=1.0, follow=1.0, drop=wc.DROP)


class Hidden(NamedTuple):
    share: float  # of the drivers who look again at every update
    follow: float  # how much of the shown advice drivers count
    drop: float  # of a road's discharge once a queue stands
    major: float  # priority of the largest road into a junction; 0.5: equal


class Record(NamedTuple):
    """Days watched in one city, all from the start: what was done and what was measured."""

    arrivals: np.ndarray  # (days, steps, origins) as counted, with noise
    setting: tuple  # gate, open, shut, advice: (days, links, periods)
    on: np.ndarray  # (days, periods + 1, links) measured vehicles at the start of each period, and at the end
    gone: np.ndarray  # (days, periods, links) measured vehicles that left within each period
    wait: np.ndarray  # (days, periods + 1, origins) measured vehicles waiting to enter


def draw_hidden(rng) -> Hidden:
    """Every behaviour is the usual one in a quarter of the cities, else anywhere in its range."""
    odd = rng.random(4) > 0.25
    return Hidden(float(np.exp(rng.uniform(np.log(0.1), 0))) if odd[0] else 1.0, float(rng.uniform(0, 1)) if odd[1] else 1.0,
                  float(rng.uniform(0, 0.3)) if odd[2] else wc.DROP, float(rng.uniform(0.5, 0.95)) if odd[3] else 0.5)


def actions(rng, net: st.Network, days: int):
    """Random trials: advice on a tenth of the inner links for ten to thirty minutes, one gate or
    speed limit in three days out of four."""
    n = len(net.links)
    gate, open_, shut, advice = np.ones((days, n, P)), np.ones((days, n, P)), np.zeros((days, n, P)), np.zeros((days, n, P))
    for k in range(days):
        for i in rng.choice(net.inner, max(3, len(net.inner) // 10), replace=False):
            p = int(rng.integers(1, 10))
            advice[k, i, p:p + int(rng.integers(2, 7))] = rng.choice((30.0, 90.0, 240.0))
        u = rng.random()
        p, q = int(rng.integers(1, 6)), int(rng.integers(2, 7))
        if u < 0.4:
            gate[k, rng.choice(net.gates), p:p + q] = rng.choice((0.25, 0.5, 0.75))
        elif u < 0.75:
            i = int(rng.choice(net.inner))
            open_[k, i, p:p + q] = net.speed_factor(i, 30.0)
    return gate, open_, shut, advice


def ordinary(days: int, n: int):
    """Days on which nothing is tried: no advice, no gate, no speed limit."""
    return np.ones((days, n, P)), np.ones((days, n, P)), np.zeros((days, n, P)), np.zeros((days, n, P))


def measured(rng, on, gone, wait):
    noise = lambda x, z: x * np.exp(rng.normal(0, z, x.shape))  # noqa: E731
    return noise(on, ON), noise(gone, FLOW), noise(wait, ON)


def believed(d, share, follow, drop, right=None) -> dict:
    """The predictor of a district under a belief. ``right``: rights of way (links,), or None for
    equal ones. A capacity drop also changes how fast the edges of a jam move."""
    pre, at = d.pre, d.pre["place"]
    out = {**pre, "share": float(share), "follow": float(follow), "drop": float(drop)}
    if abs(drop - wc.DROP) > 1e-9:
        g = data.graph(d.sc, drop=float(drop))[0]
        out.update({k: np.ascontiguousarray(np.asarray(getattr(g, k))[at], np.float32) for k in ("tw", "ts", "qs", "coast")})
        out["dn_at"] = np.concatenate([[0], np.cumsum(np.ceil(out["tw"]).astype(int) + 3)]).astype(np.int32)
    if right is not None:
        out["right"] = np.ascontiguousarray(np.asarray(right)[at], np.float32)
    return out


UNKNOWN = float("nan")  # how much of the advice drivers count, if none was ever shown


def shown(rec: Record) -> bool:
    return bool(np.any(rec.setting[3]))


def askable(B, rec: Record) -> np.ndarray:
    """The beliefs that the record can tell apart: where no advice was shown, those that differ only
    in how much of it drivers count foresee the same, so one of them is asked."""
    if shown(rec):
        return B
    B = np.array(B, float)
    B[:, 1] = 0.5
    return B[np.sort(np.unique(B, axis=0, return_index=True)[1])]


def possible(d, belief, right, days: int) -> list:
    """The predictors a planner holds for its guessed days: all alike, or, if it is unknown how much of the
    advice drivers count, with values spread over the whole range (evenly for any number of days)."""
    share, follow, drop = belief
    if np.isfinite(follow):
        return [believed(d, share, follow, drop, right)] * days
    return [believed(d, share, (0.5 + 0.618034 * k) % 1, drop, right) for k in range(days)]


@lru_cache(64)
def imagined(name: str, twentieths: int):
    """A district whose shortest links are long enough for a drop of so many twentieths."""
    from .supervisor import District

    return District(name, drop=twentieths / 20 if twentieths > 2 else None)


def foresee(pre: dict, rec: Record, seen, periods: int = P, arrivals=None, trips=None):
    """(days, periods, 2, links) foreseen from what was measured: vehicles on links at each
    period's end and vehicles that left within it. ``trips``: every day's own pattern, if it is told."""
    arr = rec.arrivals if arrivals is None else arrivals
    run = lambda q, k: wf.rollout(q, arr[k], [x[k] for x in rec.setting], minutes=5 * periods, seen=tuple(x[k] for x in seen), trace=True, threads=1)[-1]  # noqa: E731
    if trips is None:
        return run(pre, slice(None))
    return np.concatenate([run({**pre, "od": od}, slice(k, k + 1)) for k, od in enumerate(trips)])


def misfit(pre, rec: Record, trips=None):
    """(days, periods, links) squared surprise five minutes ahead in units of the noise, of the vehicles
    on a link (noise at both ends of the period) and of those that left it. The noise is judged by what
    is foreseen: judged by the noisy measurement, it would favour beliefs that foresee too little."""
    t = foresee(pre, rec, (rec.on[:, :-1], rec.wait[:, :-1]), trips=trips)
    on, gone = t[:, :, 0], t[:, :, 1]
    a = (on - rec.on[:, 1:]) / np.sqrt((ON * 1.4 * on) ** 2 + 1.0)
    b = (gone - rec.gone) / np.sqrt((FLOW * gone) ** 2 + (ON * np.maximum(on, 1.0)) ** 2 + 1.0)
    return np.minimum(a * a, 25.0) + np.minimum(b * b, 25.0)


AHEAD = 6  # periods: thirty minutes


def ahead(pre, rec: Record, on, starts, arrivals=None, trips=None) -> float:
    """The share of all vehicles that is misplaced thirty minutes ahead, at most all of them: mean over the
    days and starts at which 50 or more are there. ``on`` (days, periods + 1, links): what they are compared with."""
    off = []
    for p in starts:
        t = foresee(pre, rec, (rec.on[:, :p + 1], rec.wait[:, :p + 1]), p + AHEAD, arrivals, trips)[:, p + AHEAD - 1, 0]
        real = on[:, p + AHEAD]
        all_ = real.sum(1)
        off.append((np.abs(t - real).sum(1) / np.maximum(all_, 1e-9))[all_ >= 50])
    off = np.concatenate(off)
    return float(np.minimum(off, 1.0).mean()) if len(off) else 0.0


def judge(pre, rec: Record) -> np.ndarray:
    """(2,) of a belief on the watched days: misfit five minutes ahead, share misplaced thirty minutes ahead."""
    return np.array([misfit(pre, rec).sum(), ahead(pre, rec, rec.on, (1, 3, 5))])


def score(J) -> np.ndarray:
    """(beliefs,) both parts against the least of all beliefs tried, added; lower is better."""
    return (J / np.maximum(J.min(0), 1e-9)).sum(1)


# ---------------------------------------------------------------- practice in imagined cities
def anchors() -> np.ndarray:
    """(32, 3) beliefs (share, follow, drop) tried on what was watched, the usual one first."""
    x = [(s, f, q) for s in (1.0, 0.3, 0.1) for f in (1.0, 0.5, 0.0) for q in (wc.DROP, 0.0, 0.3)]
    return np.array(x + [(1.0, 1.0, 0.2), (0.55, 1.0, 0.1), (1.0, 0.75, 0.1), (1.0, 0.25, 0.1), (0.17, 1.0, 0.1)])


def questions(rng, n: int) -> np.ndarray:
    """(n, 3) beliefs, each part the usual one in a quarter of them."""
    u, odd = rng.random((n, 3)), rng.random((n, 3)) > 0.25
    x = np.stack([np.exp(np.log(0.08) * u[:, 0]), u[:, 1], 0.33 * u[:, 2]], 1)
    return np.where(odd, x, [[1.0, 1.0, wc.DROP]])


STRENGTH = (1.5, 2.5, 5.0, 12.0)  # rights of way tried for one road against its rivals
ROADS = 5  # of a junction, tried one by one


def rivals(g) -> tuple[np.ndarray, np.ndarray]:
    """(links,) each link's number among the roads that compete at its end, -1 without a rival or an exit,
    and the number of that junction, -1 if the link leads nowhere."""
    goes = np.bincount(g.mi, minlength=len(g.tf)) > 0
    to = np.full(len(g.tf), -1)
    first = {}
    for i, j in zip(np.asarray(g.mi), np.asarray(g.mj)):  # links that share a way out meet at one junction
        to[i] = first.setdefault(int(j), len(first)) if to[i] < 0 else to[i]
        first[int(j)] = to[i]
    out = np.full(len(g.tf), -1)
    for c in np.unique(to[to >= 0]):
        at = np.flatnonzero((to == c) & goes)
        if len(at) > 1:
            out[at] = np.arange(len(at))
    return out, to


def days_in(pre: dict, d, rng, days: int, level=(0.7, 1.3)):
    """A record of days in an imagined city ``pre``, each with its own demand and trip pattern, and those patterns."""
    drawn = [dy.draw(rng, d.net, d.r.od, level, 0.5) for _ in range(days)]
    s = actions(rng, d.net, days)
    s = tuple(np.ascontiguousarray(x, np.float32) for x in (s[0], np.minimum(s[1], np.stack([q.open_ for q in drawn])), s[2], s[3]))
    arr = np.stack([d.arrivals(q.level) for q in drawn])
    trips = [np.ascontiguousarray(d.r.od * x.split, np.float32) for x in drawn]
    trace = np.concatenate([wf.rollout({**pre, "od": od}, arr[k:k + 1], [x[k:k + 1] for x in s], trace=True, threads=1)[-1] for k, od in enumerate(trips)])
    on = np.concatenate([np.zeros((days, 1, d.n)), trace[:, :, 0]], 1)
    entry = np.flatnonzero(d.g.origin >= 0)
    came, went = arr.reshape(days, P, 60, -1).sum(2), np.zeros((days, P, arr.shape[2]))
    went[:, :, d.g.origin[entry]] = (np.diff(on, axis=1) + trace[:, :, 1])[:, :, entry]
    wait = np.maximum(np.concatenate([np.zeros((days, 1, arr.shape[2])), np.cumsum(came - went, 1)], 1), 0)
    counted = arr * np.repeat(np.exp(rng.normal(0, FLOW, came.shape)), 60, 1).astype(np.float32)
    return Record(counted, s, *measured(rng, on, trace[:, :, 1], wait)), trips


def take(rec: Record, k) -> Record:
    return Record(rec.arrivals[k], tuple(x[k] for x in rec.setting), rec.on[k], rec.gone[k], rec.wait[k])


def join(a: Record, b: Record) -> Record:
    both = lambda x, y: np.concatenate([x, y])  # noqa: E731
    return Record(both(a.arrivals, b.arrivals), tuple(np.ascontiguousarray(both(x, y), np.float32) for x, y in zip(a.setting, b.setting)),
                  both(a.on, b.on), both(a.gone, b.gone), both(a.wait, b.wait))


def local(d, rec, belief, number, group, trips=None) -> np.ndarray:
    """(1 + strengths x roads, junctions): misfit at every junction's roads, with equal rights
    and with its k-th road first."""
    J, at, out = group.max() + 1, group >= 0, []
    for right in [np.ones(d.n)] + [np.where(number == k, z, 1.0) for z in STRENGTH for k in range(ROADS)]:
        out.append(np.bincount(group[at], misfit(believed(d, *belief, right), rec, trips).sum((0, 1))[at], J))
    return np.array(out)


def near(rng, c, width: float, n: int) -> np.ndarray:
    """(n + 7, 3) beliefs around one: scattered, and with some of its parts set to the usual."""
    x = np.stack([np.exp(np.log(c[0]) + rng.normal(0, 2.3 * width, n)), c[1] + rng.normal(0, width, n), c[2] + rng.normal(0, 0.3 * width, n)], 1)
    x = np.clip(x, (0.05, 0, 0), (1, 1, 0.35))
    parts = np.array([[a >> q & 1 for q in range(3)] for a in range(1, 8)], bool)
    return np.concatenate([x, np.where(parts, [1.0, 1.0, wc.DROP], c)])


def replay(d, rec: Record, rng, first: int, more: int) -> tuple[np.ndarray, np.ndarray]:
    """Beliefs (share, follow, drop) and how each did on the watched days (:func:`judge`): the
    anchors, ``first`` others, then twice some around the best so far."""
    look = lambda B: np.array([judge(believed(d, *b), rec) for b in B])  # noqa: E731
    B = askable(np.concatenate([anchors(), questions(rng, first)]), rec)
    J = look(B)
    for width in (0.12, 0.05):
        x = askable(near(rng, B[np.argmin(score(J))], width, more), rec)
        B, J = np.concatenate([B, x]), np.concatenate([J, look(x)])
    return B, J


def replay_again(d, rec: Record, rng, belief, right, more: int) -> tuple[np.ndarray, np.ndarray]:
    """The same around a belief, now with the rights of way found at the junctions."""
    look = lambda B: np.array([judge(believed(d, *b, right), rec) for b in B])  # noqa: E731
    B = askable(np.concatenate([[belief], near(rng, belief, 0.15, more)]), rec)
    J = look(B)
    x = askable(near(rng, B[np.argmin(score(J))], 0.05, more), rec)
    return np.concatenate([B, x]), np.concatenate([J, look(x)])


def options(cap, number, group, say) -> np.ndarray:
    """(links,) rights of way: at every junction the option with the lowest ``say`` (junctions,
    strengths, roads), if that is below zero, else equal rights."""
    right = np.ones(len(cap))
    flat = say.reshape(len(say), -1)
    for j in np.flatnonzero(flat.min(1) < 0):
        z, k = divmod(int(np.argmin(flat[j])), ROADS)
        right[(group == j) & (number == k)] = STRENGTH[z]
    return right


def gains(past, number, group) -> np.ndarray:
    """(junctions, strengths, roads) by how much each option raises the misfit there; infinite if there is no such option."""
    J = past.shape[1]
    there = np.zeros((J, ROADS), bool)
    at = (number >= 0) & (number < ROADS)
    there[group[at], number[at]] = True
    there &= there.sum(1, keepdims=True) > 1
    return np.where(there[:, None], (past[1:] - past[:1]).reshape(len(STRENGTH), ROADS, J).transpose(2, 0, 1), np.inf)


MARGIN = 20.0  # a road is believed to go first if that lowers the misfit at its junction by more


def apart(g, group) -> np.ndarray:
    """(junctions,) a group for each, such that no two that share a link are in the same one; at least four, of similar size."""
    J = group.max() + 1
    near_ = [set() for _ in range(J)]
    for a, b in zip(group[np.asarray(g.mi)], group[np.asarray(g.mj)]):
        if a >= 0 and b >= 0 and a != b:
            near_[a].add(b)
            near_[b].add(a)
    out, size = np.full(J, -1), np.zeros(J + 4, int)
    for a in np.argsort([-len(x) for x in near_], kind="stable"):
        free = [q for q in range(J + 4) if q not in {out[b] for b in near_[a]}]
        q = min([x for x in free if x < 4] or free[:1], key=lambda x: size[x])
        out[a], size[q] = q, size[q] + 1
    return out


def evidence(d, rec: Record, belief, base) -> np.ndarray:
    """(days, junctions, strengths, roads) by how much each option raises that day's misfit at a junction, the
    junctions around it held at the rights of way ``base``."""
    number, group = rivals(d.g)
    part, at, J = apart(d.g, group), group >= 0, group.max() + 1

    def misfits(right):
        x = misfit(believed(d, *belief, right), rec).sum(1)
        return np.stack([np.bincount(group[at], y[at], J) for y in x])

    choices = [(1.0, -2)] + [(z, k) for z in STRENGTH for k in range(ROADS)]
    out = np.zeros((len(choices), len(rec.on), J))
    for q in range(part.max() + 1):
        mine = at & (part[np.maximum(group, 0)] == q)
        for o, (z, k) in enumerate(choices):
            out[o][:, part == q] = misfits(np.where(mine, np.where(number == k, z, 1.0), base))[:, part == q]
    return np.stack([gains(x, number, group) for x in out.transpose(1, 0, 2)])


def lasting(e) -> np.ndarray:
    """(junctions, strengths, roads) what an option adds to the misfit on a usual day plus one standard error: a
    road is believed to go first if this is below zero, so if the evidence holds from day to day. Summed
    over the days, a few with unusual trips would decide."""
    there = np.isfinite(e[0])
    x = np.where(there, e, 0.0)
    mean = x.mean(0)
    return np.where(there & (mean < -0.5), mean + x.std(0, ddof=1) / np.sqrt(len(x)), np.inf)


def practice(name: str, rng, watched: int, later: int = 12) -> dict:
    """One imagined city: what replaying the watched days shows, and how wrong the same beliefs turn
    out on later days, whose trips are told as in the exam. What was hidden is used for nothing but to
    make the days; it is returned for the reader, and for candidate c."""
    h = draw_hidden(rng)
    d = imagined(name, int(np.ceil(20 * h.drop - 1e-9)))
    city = believed(d, h.share, h.follow, h.drop, right_of_way(d.sc, h.major))
    past, _ = days_in(city, d, rng, watched)
    new, trips = days_in(city, d, rng, later)
    number, group = rivals(d.g)
    B, J = replay(d, past, rng, 24, 12)
    first = B[np.argmin(score(J))]
    here = local(d, past, first, number, group)
    right = options(d.g.cap, number, group, gains(here, number, group) + MARGIN)
    B2, J2 = replay_again(d, past, rng, first, right, 12)
    wrong = np.array([ahead(believed(d, *b, right), new, new.on, (2, 4, 6), trips=trips) for b in np.concatenate([[(1.0, 1.0, wc.DROP)], B2])])
    return dict(hidden=np.array(h), watched=watched, anchors=J[:32], beliefs=B2, judged=J2, wrong=wrong,
                junction_past=here, junction_later=local(d, new, first, number, group, trips))


# ---------------------------------------------------------------- watching the engine's city
def city_of(name: str, h: Hidden):
    """The engine's city that hides ``h``."""
    from .supervisor import District

    return District(name, major=None if h.major <= 0.5 else h.major, switch=h.share, follow=h.follow, drop=h.drop)


def watch(d, rng, days: int, level=(0.7, 1.3), trials: bool = True):
    """Days with random trials in the engine's city: the noisy record, and what really was on
    the links (days, periods + 1, links) with the real arrivals and trip patterns, for the referee.
    Without ``trials`` the same days, incidents and noise, but nothing is tried on them."""
    b, n = d.batch, d.n
    s = actions(rng, d.net, days)
    s = s if trials else ordinary(days, n)
    on, gone, wait = np.zeros((days, P + 1, n)), np.zeros((days, P, n)), np.zeros((days, P + 1, len(d.net.origins)))
    arr, open_, trips = [], [], []
    for k in range(days):
        day = dy.draw(rng, d.net, d.r.od, level, 0.5)
        now = np.minimum(s[1][k], day.open_)
        x = Setting(dy.plant_level(day, d.dests, b.dests), s[0][k], now, s[2][k], d.follow * s[3][k])
        state, left = b.begin(), np.zeros(n)
        for p in range(P):
            state, rec = b.advance(state, x, p)
            away = np.array(rec.dep[-1])
            on[k, p + 1], gone[k, p], wait[k, p + 1] = np.array(rec.arr[-1]) - away, away - left, np.array(rec.queue[-1])
            left = away
        arr.append(d.arrivals(day.level))
        open_.append(now)
        trips.append(np.ascontiguousarray(d.r.od * day.split, np.float32))
    arr, s = np.stack(arr), tuple(np.ascontiguousarray(q, np.float32) for q in (s[0], np.stack(open_), s[2], s[3]))
    counted = arr * np.repeat(np.exp(rng.normal(0, FLOW, (days, P, arr.shape[2]))), 60, 1).astype(np.float32)
    return Record(counted, s, *measured(rng, on, gone, wait)), on, arr, trips


class Diary:
    """A controller at work, with what it measured and showed written down."""

    def __init__(self, controller):
        self.controller, self.seen, self.said = controller, [], []
        self.know = getattr(controller, "know", None)

    def decide(self, p, seen):
        now = self.controller.decide(p, seen)
        self.seen.append(seen)
        self.said.append(np.array(now[3]))
        return now


def on_duty(d, rng, days: int, controller, level=(0.7, 1.3)) -> Record:
    """Ordinary days with a controller at work: ``controller(day, seed)``. Nothing is tried for the sake of learning;
    the record holds what the controller itself measured, with the errors it acted on."""
    from . import supervisor as sv

    arr, set_, on, gone, wait = [], [], [], [], []
    for _ in range(days):
        day, seed = dy.draw(rng, d.net, d.r.od, level, 0.5), int(rng.integers(2**31))
        diary = Diary(controller(day, seed))
        o = sv.drive(d, day, diary, seed=seed)
        seen, real = [*diary.seen, o.last], d.arrivals(day.level)
        came = real.reshape(P, 60, -1).sum(1)
        counted = np.stack([x.came for x in seen[1:]]) / np.where(came > 0, came, 1.0)
        arr.append(real * np.repeat(np.where(came > 0, counted, 1.0), 60, 0).astype(np.float32))
        set_.append((o.applied.gate, o.applied.open_, o.applied.shut, np.stack(diary.said, 1)))
        on.append([x.on for x in seen])
        gone.append(np.diff([x.left for x in seen], axis=0))
        wait.append([x.queue for x in seen])
    setting = tuple(np.ascontiguousarray(np.stack([np.asarray(x[k]) for x in set_]), np.float32) for k in range(4))
    return Record(np.stack(arr), setting, np.array(on), np.array(gone), np.array(wait))
