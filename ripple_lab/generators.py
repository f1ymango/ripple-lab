"""Scenario generators (Phase 2): synthetic grids, the demand used to check
and time generated networks, and the step each network allows
(docs/scenario-generators-plan.md, G1 and G3).

Every generator is a function of a seed and returns a validated scenario
dict (spec v0.2). The same seed and arguments give the same scenario.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from .engine_unsim import COASTING_SHARE
from .scenario import UNITS, from_dict

LOCAL = {"free_speed": 50.0, "capacity": 1800.0, "lanes": 1}  # per lane, veh/h
ARTERIAL = {"free_speed": 70.0, "capacity": 1800.0}  # lanes drawn from 2-3
JAM = 150.0  # veh/km/lane
BLOCK_M = (150, 400)  # block length range, drawn per row and per column, whole 10 m
BOUNDARY_KM = 0.3  # entry and exit links
INTERGREEN_S, MIN_GREEN_S, CYCLE_S = 5.0, 10.0, 60.0  # whole 5 s steps
STEPS_S = (10.0, 5.0, 2.0, 1.0)  # candidate steps, longest first
FAMILIES = ("route_choice", "signals")

SIDES = {"N": (-1, 0), "S": (1, 0), "W": (0, -1), "E": (0, 1)}  # side -> (dr, dc) of the neighbour there
OPPOSITE = {"N": "S", "S": "N", "W": "E", "E": "W"}
LEFT_OF = {"N": "E", "S": "W", "W": "N", "E": "S"}  # coming from side X, a left turn leaves towards this side


def _jid(r: int, c: int) -> str:
    return f"J{r}_{c}"


def _link(lid, a, b, length_km, cls, lanes):
    return {"link_id": lid, "from_node_id": a, "to_node_id": b, "directed": True, "facility_type": "road",
            "length": round(length_km, 3), "lanes": int(lanes), "free_speed": cls["free_speed"],
            "capacity": cls["capacity"], "rpl_jam_density": JAM}


def grid(seed: int, n: int | None = None, family: str | None = None, demand_vc: float = 1.0) -> dict:
    """A synthetic n x n grid of two-way streets (G1).

    Drawn from ``seed`` unless given: n in 3-10; ``family``, route choice
    without signals or signals with fixed splits, with equal chance; block
    lengths per row and per column in 150-400 m; arterial lanes (2-3) per
    arterial line. Rows and columns with index 1 mod 3 are arterials
    (70 km/h), the rest local streets (50 km/h, 1 lane). Each edge junction
    has an entry and an exit link per outward side. Signal grids: two stages
    per junction (EW and NS approaches), turning fractions left and right
    each in 0.05-0.15, through the rest, no U-turns. Demand: :func:`demand`
    scaled to ``demand_vc``."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 11)) if n is None else int(n)
    family = FAMILIES[int(rng.integers(2))] if family is None else family
    if family not in FAMILIES or n < 2:
        raise ValueError(f"family must be one of {FAMILIES} and n at least 2")
    dy = rng.integers(BLOCK_M[0] // 10, BLOCK_M[1] // 10 + 1, n - 1) * 10 / 1000  # km between rows r, r+1
    dx = rng.integers(BLOCK_M[0] // 10, BLOCK_M[1] // 10 + 1, n - 1) * 10 / 1000
    art_lanes = rng.integers(2, 4, n)  # used for lines with index 1 mod 3
    ys = np.concatenate([[0.0], np.cumsum(dy)])
    xs = np.concatenate([[0.0], np.cumsum(dx)])

    def street(r, c, side):  # class and lanes of the street through (r, c) towards side
        line = r if side in ("W", "E") else c  # an EW street runs along row r
        return (ARTERIAL, art_lanes[line]) if line % 3 == 1 else (LOCAL, 1)

    nodes, links = [], []
    inc, out = {}, {}  # (junction, side) -> link id
    for r in range(n):
        for c in range(n):
            nodes.append({"node_id": _jid(r, c), "x_coord": round(xs[c], 3), "y_coord": round(-ys[r], 3)})
    for r in range(n):
        for c in range(n):
            j = _jid(r, c)
            for side, (dr, dc) in SIDES.items():
                cls, lanes = street(r, c, side)
                rr, cc = r + dr, c + dc
                if 0 <= rr < n and 0 <= cc < n:
                    k = _jid(rr, cc)
                    lid = f"{j}-{k}"
                    length = abs(xs[cc] - xs[c]) + abs(ys[rr] - ys[r])
                    links.append(_link(lid, j, k, length, cls, lanes))
                    out[(j, side)], inc[(k, OPPOSITE[side])] = lid, lid
                else:
                    o, d = f"O{j}{side}", f"D{j}{side}"
                    x, y = xs[c] + dc * BOUNDARY_KM, -ys[r] - dr * BOUNDARY_KM
                    nodes += [{"node_id": o, "x_coord": round(x, 3), "y_coord": round(y, 3)},
                              {"node_id": d, "x_coord": round(x, 3), "y_coord": round(y, 3)}]
                    links += [_link(f"in{j}{side}", o, j, BOUNDARY_KM, cls, lanes),
                              _link(f"out{j}{side}", j, d, BOUNDARY_KM, cls, lanes)]
                    inc[(j, side)], out[(j, side)] = f"in{j}{side}", f"out{j}{side}"

    sc = {"ripple_scenario": "0.2", "name": f"{n}x{n} grid, {family.replace('_', ' ')}, seed {seed}",
          "description": "Synthetic grid (docs/scenario-generators-plan.md, G1); generated demand (G3).",
          "config": dict(UNITS), "node": nodes, "link": links, "physics": {"capacity_drop": 0.1}}
    if family == "signals":
        splits, levers = [], []
        for r in range(n):
            for c in range(n):
                j = _jid(r, c)
                for side in SIDES:
                    left, right = rng.uniform(0.05, 0.15, 2)
                    # through (towards the opposite side) takes the remainder
                    moves = {LEFT_OF[side]: left, OPPOSITE[LEFT_OF[side]]: right, side: 0.0}
                    splits += [{"from_link_id": inc[(j, side)], "to_link_id": out[(j, s)], "share": round(float(f), 4)}
                               for s, f in moves.items()]
                levers.append({"lever_id": j, "type": "signal", "node_id": j,
                               "stages": [{"stage_id": "EW", "link_ids": [inc[(j, "W")], inc[(j, "E")]]},
                                          {"stage_id": "NS", "link_ids": [inc[(j, "N")], inc[(j, "S")]]}],
                               "intergreen_s": INTERGREEN_S, "min_green_s": MIN_GREEN_S, "cycle_s": CYCLE_S})
        sc["behaviour"] = {"model": "fixed_splits", "splits": splits}
        sc["levers"] = levers
    else:
        sc["behaviour"] = {"model": "dynamic_user_optimum", "update_interval_s": 300}
    sc["demand"] = []
    sc["demand"] = demand(sc, demand_vc)
    return from_dict(sc)


# --------------------------------------------------------------------------- G3: demand for checks and timing
PROFILE_MIN = [0.0, 10.0, 30.0, 40.0]  # ramp up, flat, ramp down; zero after minute 40
DECAY_KM = 1.0


def _origins_destinations(sc):
    out_deg = {nd["node_id"]: 0 for nd in sc["node"]}
    in_deg = dict(out_deg)
    for l in sc["link"]:
        out_deg[l["from_node_id"]] += 1
        in_deg[l["to_node_id"]] += 1
    origins = [k for k in out_deg if in_deg[k] == 0 and out_deg[k] > 0]
    dests = [k for k in out_deg if out_deg[k] == 0 and in_deg[k] > 0]
    return origins, dests


def _boundary_link(sc, node, leaving):
    key = "from_node_id" if leaving else "to_node_id"
    (l,) = [l for l in sc["link"] if l[key] == node]
    return l


def gravity(sc: dict) -> dict[tuple[str, str], float]:
    """Unscaled OD weights: entry capacity x exit capacity x exp(-distance /
    1 km), straight-line distance between the origin and destination nodes;
    no pair at the same boundary point."""
    xy = {nd["node_id"]: (nd.get("x_coord", 0.0), nd.get("y_coord", 0.0)) for nd in sc["node"]}
    origins, dests = _origins_destinations(sc)
    w = {}
    for o in origins:
        lo = _boundary_link(sc, o, True)
        for d in dests:
            ld = _boundary_link(sc, d, False)
            if lo["to_node_id"] == ld["from_node_id"] and xy[o] == xy[d]:
                continue  # same boundary point: a U-turn
            dist = math.dist(xy[o], xy[d])
            w[(o, d)] = (lo["capacity"] * lo["lanes"]) * (ld["capacity"] * ld["lanes"]) * math.exp(-dist / DECAY_KM)
    return w


def free_flow_paths(sc: dict) -> dict[str, tuple[dict[str, float], dict[str, str | None]]]:
    """Per origin: free-flow times (h) to every node and the link used to
    reach it (Dijkstra on length / free speed)."""
    adj: dict[str, list] = {nd["node_id"]: [] for nd in sc["node"]}
    for l in sc["link"]:
        adj[l["from_node_id"]].append((l["length"] / l["free_speed"], l["to_node_id"], l["link_id"]))
    res = {}
    for o in _origins_destinations(sc)[0]:
        dist, via, heap = {o: 0.0}, {o: None}, [(0.0, o)]
        while heap:
            t, a = heapq.heappop(heap)
            if t > dist[a]:
                continue
            for tt, b, lid in sorted(adj[a]):
                if t + tt < dist.get(b, math.inf) - 1e-12:
                    dist[b], via[b] = t + tt, lid
                    heapq.heappush(heap, (t + tt, b))
        res[o] = (dist, via)
    return res


def _loads(sc: dict, rates: dict[tuple[str, str], float]) -> dict[str, float]:
    """Link flows (veh/h) for constant OD rates: all-or-nothing on free-flow
    shortest paths (route choice), or propagated through the turning
    fractions (fixed splits)."""
    links = {l["link_id"]: l for l in sc["link"]}
    flow = {lid: 0.0 for lid in links}
    if sc["behaviour"]["model"] == "fixed_splits":
        shares: dict[str, dict[str, float]] = {}
        outs: dict[str, list[str]] = {}
        for l in sc["link"]:
            outs.setdefault(l["from_node_id"], []).append(l["link_id"])
        for s in sc["behaviour"]["splits"]:
            shares.setdefault(s["from_link_id"], {})[s["to_link_id"]] = s["share"]
        for i, sh in shares.items():  # the one outgoing link not listed takes the rest
            rest = [o for o in outs[links[i]["to_node_id"]] if o not in sh]
            if len(rest) == 1:
                sh[rest[0]] = 1.0 - sum(sh.values())
        entry = {lid: 0.0 for lid in links}
        for (o, _), v in rates.items():
            entry[_boundary_link(sc, o, True)["link_id"]] += v
        flow = dict(entry)
        for _ in range(1000):
            new = dict(entry)
            for i, sh in shares.items():
                for j, f in sh.items():
                    new[j] += f * flow[i]
            if max(abs(new[k] - flow[k]) for k in flow) < 1e-9:
                return new
            flow = new
        return flow
    paths = free_flow_paths(sc)
    for (o, d), v in rates.items():
        _, via = paths[o]
        node = d
        while via[node] is not None:
            lid = via[node]
            flow[lid] += v
            node = links[lid]["from_node_id"]
    return flow


def saturation(sc: dict, flows: dict[str, float]) -> float:
    """The largest volume-to-capacity ratio. Route choice: link flow over
    lanes x capacity. Signals: the junctions' degree of saturation under a
    Webster plan, Y C / (C - L), which equals the critical approaches' flow
    over saturation flow x green share."""
    links = {l["link_id"]: l for l in sc["link"]}
    vc = lambda lid: flows[lid] / (links[lid]["lanes"] * links[lid]["capacity"])
    if sc["behaviour"]["model"] != "fixed_splits":
        return max(vc(lid) for lid in links)
    worst = 0.0
    for lv in sc.get("levers", []):
        if lv["type"] != "signal":
            continue
        y = sum(max(vc(lid) for lid in st["link_ids"]) for st in lv["stages"])
        lost = len(lv["stages"]) * lv["intergreen_s"]
        worst = max(worst, y * lv["cycle_s"] / (lv["cycle_s"] - lost))
    return worst


def demand(sc: dict, vc: float = 1.0) -> list[dict]:
    """G3 demand rows: gravity OD scaled so that the largest volume-to-capacity
    ratio (:func:`saturation`) at the flat peak equals ``vc``; profile 0 at
    minute 0, peak from 10 to 30, 0 at 40."""
    w = gravity(sc)
    load = saturation(sc, _loads(sc, w))
    scale = vc / load
    return [{"origin_node_id": o, "destination_node_id": d,
             "profile": {"minutes": list(PROFILE_MIN), "veh_h": [0.0, round(v * scale, 6), round(v * scale, 6), 0.0]}}
            for (o, d), v in sorted(w.items()) if v * scale > 1e-6]


def free_flow_tts_veh_h(sc: dict) -> float:
    """Known answer S6: total time spent if every vehicle crosses its free-flow
    shortest path, from the demand rows' total vehicles."""
    paths = free_flow_paths(sc)
    total = 0.0
    for row in sc["demand"]:
        m, v = row["profile"]["minutes"], row["profile"]["veh_h"]
        veh = float(np.trapezoid(v, m)) / 60.0
        total += veh * paths[row["origin_node_id"]][0][row["destination_node_id"]]
    return total


# --------------------------------------------------------------------------- the step a network allows
def fastest_kmh(u: float, qc: float, kj: float, d: float, share: float = COASTING_SHARE) -> float:
    """The faster of a link's free speed and its fastest backward wave under
    drop="moving" (van der Gun et al., 2017, eq. 25), per lane, km/h."""
    kc, qd = qc / u, (1 - d) * qc
    wd = qd / (kj - qd / u)
    ks = kc + share * (kj - kc)
    return max(u, (qc - wd * (kj - ks)) / (ks - kc), qc / (kj - kc), wd)


def step_s(sc: dict) -> float:
    """The longest step in 10, 5, 2, 1 s that every road link allows: L >= u dt
    (UNsim) and L >= |w| dt (drop="moving", van der Gun et al. eq. 31), with
    the scenario's capacity drop and coasting density, and that divides every
    signal time. Conservative: the moving rule is applied to every road link,
    signal approaches included."""
    phys = sc.get("physics", {})
    d = float(phys.get("capacity_drop", 0.0))
    share = float(phys.get("coasting_density", COASTING_SHARE))
    limit = math.inf
    for l in sc["link"]:
        if l.get("facility_type", "road") in ("on_ramp", "off_ramp"):
            continue
        v = fastest_kmh(l["free_speed"], l["capacity"], l.get("rpl_jam_density", 150.0), d, share)
        limit = min(limit, l["length"] * 3600 / v)  # s
    times = [lv[k] for lv in sc.get("levers", []) if lv["type"] == "signal"
             for k in ("intergreen_s", "min_green_s", "max_green_s", "cycle_s") if k in lv]
    for s in STEPS_S:
        if s <= limit + 1e-9 and all(abs(t / s - round(t / s)) < 1e-9 for t in times):
            return s
    raise ValueError(f"a link needs a step under 1 s ({limit:.2f} s)")
