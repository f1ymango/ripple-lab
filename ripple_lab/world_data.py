"""Truth runs as training and test material for the world model: loading,
padding networks to common shapes, and shares and arrivals per run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import world_core as wc
from . import world_model as wm

DATA = Path(__file__).resolve().parent.parent / "data" / "world"
SIZES = ((130, 360, 26, 24), (240, 800, 32, 32), (445, 1605, 48, 48))  # links, movements, destinations, origins
WINDOW = 80  # steps of history


def scenario(name: str) -> dict:
    from . import osm
    from .generators import grid

    return grid(int(name[5:]), family="route_choice") if name.startswith("grid-") else osm.district(name)


class Truth(NamedTuple):
    name: str
    g: wc.Graph
    r: wm.Routes
    arrivals: np.ndarray  # (runs, steps, origins) vehicles per step
    setting: tuple  # gate, open_, shut, advice: (runs, links, periods)
    on: np.ndarray  # (runs, minutes, links) vehicles on links at each minute's end
    queue: np.ndarray  # (runs, minutes, origins)
    tts: np.ndarray  # (runs, 61) vehicle-hours spent since the start, each minute
    turn: np.ndarray  # (runs, 61, movements) cumulative
    dep: np.ndarray  # (runs, 61, links) cumulative vehicles that left
    level: np.ndarray  # (runs,) mean demand level
    notes: list


def graph(sc: dict, dt: float = 5.0, drop: float = wc.DROP) -> tuple[wc.Graph, wm.Routes]:
    """The world model's view of a scenario; movements in the truth runs' order."""
    ends = [(l["from_node_id"], l["to_node_id"]) for l in sc["link"]]
    moves = [(i, j) for i, a in enumerate(ends) for j, b in enumerate(ends) if a[1] == b[0]]
    return wc.graph(sc, np.array([i for i, _ in moves]), np.array([j for _, j in moves]), dt, drop), wm.routes(sc)


def arrivals(sc: dict, level: np.ndarray, dt: float = 5.0, horizon_s: float = 3600.0) -> np.ndarray:
    """(runs, steps, origins): vehicles arriving per step under demand levels
    (runs, origins, periods)."""
    from .engine_unsim import Engine

    e = Engine(sc, dt, horizon_s)
    base = {o: np.zeros(e.tsize) for o in e.origin_nodes}
    for o, _, rate in e.origins:
        base[o] = base[o] + rate * dt
    b = np.stack([base[o] for o in e.origin_nodes])
    steps = np.repeat(level, e.route_update_steps, axis=2)[:, :, :e.tsize]
    return (b[None] * steps).transpose(0, 2, 1).astype(np.float32)


def load(folder: str, name: str, dt: float = 5.0) -> Truth:
    sc = scenario(name)
    d = np.load(DATA / folder / f"{name}.npz")
    g, r = graph(sc, dt)
    if not (np.array_equal(g.mi, d["move_in"]) and np.array_equal(g.mj, d["move_out"])):
        raise ValueError(f"{name}: the runs were made on another version of the network")
    return Truth(name, g, r, arrivals(sc, d["set_level"], dt),
                 tuple(d["set_" + k] for k in ("gate", "open_", "shut", "advice")),
                 (d["arr"] - d["dep"])[:, 2::2], d["queue"][:, 2::2], d["tts"][:, ::2], d["turn"], d["dep"][:, ::2],
                 d["set_level"].mean((1, 2)), json.loads(str(d["notes"])))


def names(folder: str) -> list[str]:
    return sorted(p.stem for p in (DATA / folder).glob("*.npz"))


def true_shares(t: Truth) -> np.ndarray:
    """(runs, minutes, movements): how each link's outflow split. A minute
    without outflow keeps the last split seen (equal at first)."""
    f = np.maximum(np.diff(t.turn, axis=1), 0)
    n, mi = t.on.shape[2], t.g.mi
    tot = np.zeros(f.shape[:2] + (n,), np.float32)
    np.add.at(tot, (slice(None), slice(None), mi), f)
    b = np.where(tot[:, :, mi] > 1e-3, f / np.maximum(tot[:, :, mi], 1e-9), np.nan)
    last = np.broadcast_to(1.0 / np.bincount(mi, minlength=n)[mi], b[:, 0].shape)
    for m in range(b.shape[1]):
        last = np.where(np.isnan(b[:, m]), last, b[:, m])
        b[:, m] = last
    return b.astype(np.float32)


def size_of(t: Truth) -> int:
    need = (t.on.shape[2] + 1, len(t.g.mi) + 1, t.r.od.shape[1], t.r.od.shape[0])
    return next(k for k, s in enumerate(SIZES) if all(a <= b for a, b in zip(need, s)))


def _pad(x, n, axis=0, value=0):
    w = [(0, 0)] * x.ndim
    w[axis] = (0, n - x.shape[axis])
    return np.pad(x, w, constant_values=value)


def pad(t: Truth, size: tuple) -> Truth:
    """The same network with unused links, movements, destinations and origins
    added. Unused links have no capacity; unused movements join the last one
    to itself."""
    n, M, D, O = size
    g, r = t.g, t.r
    g = wc.Graph(_pad(g.tf, n, value=1), _pad(g.tw, n, value=1), _pad(g.ts, n, value=1), _pad(g.cap, n), _pad(g.store, n, value=1),
                 _pad(g.coast, n), _pad(g.qs, n),
                 _pad(g.origin, n, value=-1), _pad(g.exit, n, value=False), *wc.movements(_pad(g.mi, M, value=n - 1), _pad(g.mj, M, value=n - 1), n))
    r = wm.Routes(_pad(r.free_s, n, value=1), _pad(r.kc, n, value=1), _pad(r.wave, n, value=1),
                  _pad(_pad(r.ends_at, n), D, 1), _pad(_pad(r.od, O), D, 1))
    s = tuple(_pad(x, n, 1, v) for x, v in zip(t.setting, (1, 1, 0, 0)))
    return t._replace(g=g, r=r, arrivals=_pad(t.arrivals, O, 2), setting=s, on=_pad(t.on, n, 2), queue=_pad(t.queue, O, 2),
                      turn=_pad(t.turn, M, 2), dep=_pad(t.dep, n, 2))


def start(n_links: int, n_dests: int, n_origins: int, window: int = WINDOW) -> wm.World:
    """An empty network of a padded shape (:func:`world_model.start`)."""
    z = lambda *s: np.zeros(s, np.float32)  # noqa: E731
    core = wc.State(z(window, n_links), z(window, n_links), z(n_origins), z(n_links), z(n_links), z(n_links) + wc.NONE, z(n_links))
    return wm.World(core, z(n_links, n_dests), z(n_links, n_dests))
