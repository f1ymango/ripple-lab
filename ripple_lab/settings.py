"""Random demand, incidents and lever settings for truth runs
(docs/e3-world-model.md). Everything is a function of a NumPy generator."""

from __future__ import annotations

import numpy as np

from .generators import free_flow_paths
from .rollout import Setting

HIGH_SHARE = 0.2  # share of runs with demand level above 1
LEVELS = (0.5, 1.0, 1.3)
LEVERS = ("gate", "speed", "lane", "close", "advice")


class Network:
    """What the samplers need to know about a scenario's links."""

    def __init__(self, sc: dict):
        self.sc = sc
        self.links = [l["link_id"] for l in sc["link"]]
        self.lanes = np.array([l["lanes"] for l in sc["link"]], int)
        self.u = np.array([l["free_speed"] for l in sc["link"]], float)
        self.km = np.array([l["length"] for l in sc["link"]], float)
        self.cap = np.array([l["capacity"] for l in sc["link"]], float)  # per lane
        self.jam = np.array([l["rpl_jam_density"] for l in sc["link"]], float)
        ends = [(l["from_node_id"], l["to_node_id"]) for l in sc["link"]]
        tails, heads = {a for a, _ in ends}, {b for _, b in ends}
        self.entry = np.array([a not in heads for a, _ in ends])
        self.exit = np.array([b not in tails for _, b in ends])
        self.inner = np.nonzero(~self.entry & ~self.exit)[0]
        self.origins = list(dict.fromkeys(r["origin_node_id"] for r in sc["demand"]))
        self.gates = np.array([i for i in np.nonzero(self.entry)[0] if ends[i][0] in self.origins], int)
        self.multi = self.inner[self.lanes[self.inner] >= 2]
        self.pairs = [(r["origin_node_id"], r["destination_node_id"]) for r in sc["demand"]]
        self._closable = None

    def closable(self) -> np.ndarray:
        """Inner links whose removal leaves every demand pair connected."""
        if self._closable is None:
            ok = []
            for i in self.inner:
                sc = {**self.sc, "link": [l for k, l in enumerate(self.sc["link"]) if k != i]}
                paths = free_flow_paths(sc)
                if all(d in paths[o][0] for o, d in self.pairs):
                    ok.append(i)
            self._closable = np.array(ok, int)
        return self._closable

    def speed_factor(self, i, v):
        """c(v) / c of a triangular diagram under limit v (docs/speed-limits-unsim.md)."""
        w = self.cap[i] / (self.jam[i] - self.cap[i] / self.u[i])
        return np.minimum(1.0, v * w * self.jam[i] / (v + w) / self.cap[i])


    def slower_h(self, i, v):
        """Hours a vehicle loses crossing link i under limit v, which UNsim's link
        model does not simulate (docs/speed-limits-unsim.md)."""
        return self.km[i] * np.maximum(1 / v - 1 / self.u[i], 0.0)


def demand_level(rng, net: Network, periods: int) -> np.ndarray:
    lo, mid, hi = LEVELS
    level = rng.uniform(mid, hi) if rng.random() < HIGH_SHARE else rng.uniform(lo, mid)
    n = len(net.origins)
    return level * np.exp(rng.normal(0, 0.2, (n, 1))) * np.exp(rng.normal(0, 0.1, (n, periods)))


def incident(rng, net: Network, s: Setting, p: float = 0.5) -> dict | None:
    """With chance ``p``, one inner link loses a lane (half its capacity if it
    has one lane) for 10-30 minutes from minute 5-25. Changes ``s``."""
    if rng.random() >= p:
        return None
    i = int(rng.choice(net.inner))
    start, length = int(rng.integers(1, 6)), int(rng.integers(2, 7))
    share = (net.lanes[i] - 1) / net.lanes[i] if net.lanes[i] > 1 else 0.5
    s.open_[i, start:start + length] = np.minimum(s.open_[i, start:start + length], share)
    return {"link": i, "start": start, "periods": length, "open": float(share)}


def pull(rng, net: Network, s: Setting, kind: str, start: int, stop: int | None = None) -> dict | None:
    """Apply one random lever of a kind to ``s`` over periods start-stop."""
    t = slice(start, stop)
    if kind == "gate":
        k = int(rng.integers(1, max(2, len(net.gates) // 2 + 1)))
        rows = rng.choice(net.gates, k, replace=False)
        value = float(rng.uniform(0.2, 0.9))
        s.gate[rows, t] = value
    elif kind == "speed":
        rows = rng.choice(net.inner, min(len(net.inner), int(rng.integers(2, 9))), replace=False)
        value = float(rng.choice([10, 15, 20, 30]))
        s.open_[rows, t] = np.minimum(s.open_[rows, t], net.speed_factor(rows, value)[:, None])
    elif kind == "lane":
        if not len(net.multi):
            return None
        rows = rng.choice(net.multi, 1)
        value = float((net.lanes[rows[0]] - 1) / net.lanes[rows[0]])
        s.open_[rows, t] = np.minimum(s.open_[rows, t], value)
    elif kind == "close":
        if not len(net.closable()):
            return None
        rows, value = rng.choice(net.closable(), 1), 1.0
        s.shut[rows, t] = 1.0
    elif kind == "advice":
        rows = rng.choice(net.inner, min(len(net.inner), int(rng.integers(1, 5))), replace=False)
        value = float(rng.uniform(20, 300))
        s.advice[rows, t] = value
    else:
        raise ValueError(kind)
    return {"kind": kind, "links": [int(r) for r in rows], "value": value, "start": start}


def neutral(net: Network, periods: int) -> Setting:
    n = len(net.links)
    one, zero = np.ones((n, periods)), np.zeros((n, periods))
    return Setting(np.ones((len(net.origins), periods)), one, one.copy(), zero, zero.copy())


def training_run(rng, net: Network, periods: int) -> tuple[Setting, dict]:
    """Demand, perhaps an incident, and 0-3 levers from random times on."""
    s = neutral(net, periods)._replace(level=demand_level(rng, net, periods))
    note = {"incident": incident(rng, net, s), "levers": []}
    for kind in rng.choice(LEVERS, int(rng.integers(0, 4)), replace=False):
        note["levers"].append(pull(rng, net, s, str(kind), int(rng.integers(0, 8))))
    return s, note


def candidates(rng, net: Network, periods: int, start: int, count: int) -> tuple[list[Setting], list[dict]]:
    """One situation (demand, perhaps an incident) and ``count`` settings for
    it: do nothing first, then one lever of each kind in turn, some paired."""
    base = neutral(net, periods)._replace(level=demand_level(rng, net, periods))
    inc = incident(rng, net, base)
    out, notes = [base], [{"incident": inc, "levers": []}]
    k = 0
    while len(out) < count:
        s = Setting(*(x.copy() for x in base))
        pulls = [pull(rng, net, s, LEVERS[k % len(LEVERS)], start)]
        if k % 3 == 2:
            pulls.append(pull(rng, net, s, LEVERS[int(rng.integers(len(LEVERS)))], start))
        k += 1
        if any(pulls):
            out.append(s)
            notes.append({"incident": inc, "levers": [p for p in pulls if p]})
    return out, notes
