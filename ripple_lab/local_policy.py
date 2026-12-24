"""A local control rule with weights: from eight measurements at a link to the
advice shown for it, and to the gate where drivers enter.

``world_fast.c`` runs it inside the world model (one weight vector per
candidate); :class:`Rule` runs the same rule on measurements from an engine.
With weight ``k`` on the first measurement only it is marginal-cost guidance:
the advice is ``k`` times the present delay."""

from __future__ import annotations

import numpy as np

from .world_fast import POLICY_F

FEATURES = ("delay, min", "occupancy", "highest occupancy ahead", "outflow / capacity, last period", "delay a period ago, min",
            "advice a period ago, min", "free-flow time, min", "share of capacity open")
NAMES = ("delay", "occupancy", "ahead", "outflow", "late", "before", "free", "open")  # the same, short
MOST_ADVICE, LEAST_GATE = 5.0, 0.2  # minutes; share of capacity


def size(hidden: int) -> int:
    return 2 * (POLICY_F + 1) + hidden * (POLICY_F + 3)


def marginal(k: float, smooth: float = 0.0, hidden: int = 0) -> np.ndarray:
    """advice = k x ((1 - smooth) x delay now + smooth x delay a period ago)."""
    w = np.zeros(size(hidden), np.float32)
    w[0], w[4] = k * (1 - smooth), k * smooth
    return w


def line(always: float = 0.0, hidden: int = 0, **per) -> np.ndarray:
    """advice = always + sum of weight x measurement, in minutes, kept between 0
    and MOST_ADVICE; no gates. Measurements by the names in NAMES."""
    w = np.zeros(size(hidden), np.float32)
    w[POLICY_F] = always
    for name, k in per.items():
        w[NAMES.index(name)] = k
    return w


class Rule:
    """The rule on one network; call once per period with vehicles on links
    and cumulative departures. ``store``, ``cap`` (per 5 s step) and the cost
    constants come from the world model's graph and routes."""

    def __init__(self, g, r, weights, start: int = 1):
        self.g, self.r, self.w, self.start = g, r, np.asarray(weights, float), start
        self.hidden = (len(self.w) - size(0)) // (POLICY_F + 3)
        n = len(g.tf)
        self.late, self.before, self.said = np.zeros(n), np.zeros(n), np.zeros(n)
        self.period = 0
        self.inner = np.bincount(g.mi, minlength=n) > 0

    def delay(self, on):
        """Minutes of delay on each link, as the engine's route choice sees it."""
        x = np.maximum(on, 1e-6)
        slow = self.r.wave * x / np.maximum(self.g.store - x, 1e-3 * self.g.store)
        return np.where(x <= self.r.kc, 0.0, np.maximum(slow - self.r.free_s, 0.0)) / 60

    def __call__(self, on, left, open_):
        """(advice in seconds, gate share) for the period that begins."""
        full = on / self.g.store
        ahead = np.zeros(len(on))
        np.maximum.at(ahead, self.g.mi, full[self.g.mj])
        slow = self.delay(on)
        x = np.stack([np.minimum(slow, 10), full, ahead, (left - self.before) / (60 * self.g.cap), np.minimum(self.late, 10), self.said,
                      self.r.free_s / 60, open_], axis=1)
        self.late, self.before = slow, np.array(left)
        self.period += 1
        n = len(on)
        if self.period <= self.start:
            return np.zeros(n), np.ones(n)
        F, H, w = POLICY_F, self.hidden, self.w
        line = w[:2 * (F + 1)].reshape(2, F + 1)
        say = x @ line[:, :F].T + line[:, F]
        if H:
            a = w[2 * (F + 1):2 * (F + 1) + H * (F + 1)].reshape(H, F + 1)
            say = say + np.maximum(x @ a[:, :F].T + a[:, F], 0) @ w[2 * (F + 1) + H * (F + 1):].reshape(H, 2)
        entry = self.g.origin >= 0
        self.said = np.where(self.inner & ~entry, np.clip(say[:, 0], 0, MOST_ADVICE), 0.0)
        return 60 * self.said, np.where(entry, np.clip(1 + say[:, 1], LEAST_GATE, 1), 1.0)
