"""Search over lever settings with the compiled world model: the ripple map
screens every single lever, then combinations of the useful ones are bred.

A plan is a set of :class:`Action`, each one lever on one link from the
decision on, for a number of periods. The planner never sees the engine."""

from __future__ import annotations

import time
from typing import NamedTuple

import numpy as np

from . import world_fast as wf

FIELD = {"gate": 0, "speed": 1, "lane": 1, "close": 2, "advice": 3, "rule": 4}  # position in a setting; rule: the local rule
VALUES = {"gate": (0.25, 0.5, 0.75), "speed": (15.0, 30.0), "lane": (1.0,), "close": (1.0,), "advice": (30.0, 90.0, 240.0)}


class Action(NamedTuple):
    kind: str
    link: int
    value: float  # gate: share of capacity; speed: km/h; lane: lanes closed; advice: seconds
    periods: int  # how long it acts


def choices(net, kinds, spans) -> list[Action]:
    """Every single action a district offers."""
    where = {"gate": net.gates, "speed": net.inner, "lane": net.multi, "advice": net.inner,
             "close": net.closable() if "close" in kinds else ()}
    return [Action(k, int(i), v, s) for k in kinds for i in where[k] for v in VALUES[k] for s in spans]


def apply(net, setting, p0: int, plan) -> None:
    """Write a plan into one setting (four (links, periods) arrays) in place."""
    for a in plan:
        if a.kind == "rule":
            continue
        x, t = setting[FIELD[a.kind]], slice(p0, p0 + a.periods)
        if a.kind == "gate":
            x[a.link, t] = a.value
        elif a.kind == "speed":
            x[a.link, t] = np.minimum(x[a.link, t], net.speed_factor(a.link, a.value))
        elif a.kind == "lane":
            x[a.link, t] = np.minimum(x[a.link, t], (net.lanes[a.link] - a.value) / net.lanes[a.link])
        else:
            x[a.link, t] = a.value


class Twin:
    """A district in the compiled world model, run from the start of the day."""

    def __init__(self, sc: dict, net, periods: int):
        from . import world_data as data

        self.net, self.periods = net, periods
        self.pre = wf.prepare(*data.graph(sc))

    def cost(self, arrivals, base, p0: int, plans, chunk: int = 512, threads=None):
        """(plans, days): vehicle-hours from period ``p0`` to the end, for
        each of the ``arrivals`` (days, steps, origins) and matching ``base``
        settings (four (days, links, periods) arrays). Also the vehicles on
        links at the end."""
        days = len(arrivals)
        J, left = np.empty((len(plans), days)), np.empty((len(plans), days))
        for d in range(days):
            for k in range(0, len(plans), chunk):
                part = plans[k:k + chunk]
                s = [np.repeat(x[d][None], len(part), axis=0).astype(np.float32) for x in base]
                for q, plan in enumerate(part):
                    apply(self.net, [x[q] for x in s], p0, plan)
                spent, on = wf.rollout(self.pre, arrivals[d:d + 1], s, minutes=5 * self.periods, threads=threads)
                J[k:k + chunk, d] = spent[:, 5 * p0:].sum(1)
                left[k:k + chunk, d] = on.sum(1)
        return J, left


def valid(plan) -> bool:
    """At most one action per lever and link; closures one at a time, since
    only single closures are known to leave every trip a way."""
    keys = [(FIELD[a.kind], a.link) for a in plan]
    return len(set(keys)) == len(keys) and sum(a.kind == "close" for a in plan) <= 1


def search(score, singles: list[Action], rng, start=(), screen=None, size: int = 256, generations: int = 8, most: int = 12, keep: int = 24):
    """Best plan found and its score. ``score(plans)`` gives one number per
    plan, lower is better, the first being to do nothing. ``start``: plans to try
    as well (the last decision's). ``screen``: a cheaper score for the single
    levers; the best of them are then scored in full."""
    plans = [(), *start, *((a,) for a in singles)]
    J = np.asarray((screen or score)(plans))
    zero = J[0] if np.isfinite(J[0]) else J[np.isfinite(J)].max(initial=0.0)
    gain = {p[0]: zero - j for p, j in zip(plans, J) if len(p) == 1}
    good = sorted((a for a, g in gain.items() if g > 1e-3 * abs(zero) * 0.1), key=lambda a: -gain[a])[:64]
    tried = len(plans)
    if screen is not None:
        plans = list(dict.fromkeys([(), *start, *(plans[k] for k in np.argsort(J)[:keep])]))
        J = np.asarray(score(plans))
        tried += len(plans)
    if not good:
        k = int(np.argmin(J))
        return plans[k], float(J[k]), {"zero": float(zero), "tried": tried}
    weight = np.array([gain[a] for a in good])
    weight = 0.5 * weight / weight.sum() + 0.5 / len(good)
    order = np.argsort(J)[:keep]
    elite = [(float(J[k]), plans[k]) for k in order]
    for _ in range(generations):
        kids, seen = [], {frozenset(p) for _, p in elite}
        for _ in range(8 * size):
            if len(kids) == size:
                break
            mum = elite[int(len(elite) * rng.random() ** 2)][1]
            r = rng.random()
            if r < 0.35:  # two plans joined
                kid = dict(((FIELD[a.kind], a.link), a) for a in elite[rng.integers(len(elite))][1])
                kid.update(((FIELD[a.kind], a.link), a) for a in mum)
                kid = list(kid.values())
            else:
                kid = list(mum)
                if r < 0.75 or not kid:  # one to three useful levers more
                    for q in rng.choice(len(good), min(len(good), int(rng.integers(1, 4))), replace=False, p=weight):
                        a = good[q]
                        kid = [b for b in kid if (FIELD[b.kind], b.link) != (FIELD[a.kind], a.link)] + [a]
                if r >= 0.65 and len(kid) > 1:  # one fewer
                    kid.pop(int(rng.integers(len(kid))))
            if len(kid) > most:
                kid = [kid[q] for q in rng.choice(len(kid), most, replace=False)]
            kid = tuple(sorted(kid))
            if valid(kid) and frozenset(kid) not in seen:
                seen.add(frozenset(kid))
                kids.append(kid)
        if not kids:
            break
        j = np.asarray(score(kids))
        tried += len(kids)
        elite = sorted(elite + [(float(a), b) for a, b in zip(j, kids)], key=lambda x: (x[0], len(x[1])))[:keep]
    return elite[0][1], elite[0][0], {"zero": float(zero), "tried": tried}


def plan_once(twin: Twin, arrivals, base, p0, kinds, spans, rng, **kw):
    """One plan for one known day (no uncertainty)."""
    t = time.perf_counter()
    singles = choices(twin.net, kinds, spans)
    out = search(lambda ps: twin.cost(arrivals, base, p0, ps)[0].mean(1), singles, rng, **kw)
    out[2]["seconds"] = time.perf_counter() - t
    return out
