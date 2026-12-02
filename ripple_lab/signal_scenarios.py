"""Signal test scenarios built in code (spec v0.2): the isolated junction of
the known-answer tests, and the Kouvelas-type 2x2 grid
(docs/signals-literature-and-plan.md). ``scenarios/signal_*.json`` are
written from these builders so the files and the tests cannot drift."""

from __future__ import annotations

from .scenario import UNITS, from_dict


def _link(lid, a, b, length, lanes=1, speed=50.0, cap=1800.0, jam=150.0):
    return {"link_id": lid, "from_node_id": a, "to_node_id": b, "directed": True, "facility_type": "road",
            "length": length, "lanes": lanes, "free_speed": speed, "capacity": cap, "rpl_jam_density": jam}


def isolated(v_west: float = 600.0, v_south: float = 300.0, minutes: float = 30.0, approach_km: float = 0.5,
             exit_km: float = 0.5, intergreen_s: float = 5.0, min_green_s: float = 5.0, south_turns: dict | None = None,
             extra_exit: bool = False) -> dict:
    """One junction J: approach ``a`` from the west (to exit ``b``, east) and
    ``c`` from the south (to exit ``d``, north), 1 lane each, 1,800 veh/h,
    50 km/h. Two stages: [a], [c]. ``extra_exit`` adds a third exit ``x``
    and ``south_turns`` sets c's shares, for the turning-fraction test."""
    nodes = [{"node_id": n} for n in ("W", "J", "E", "S", "N")]
    links = [_link("a", "W", "J", approach_km), _link("b", "J", "E", exit_km),
             _link("c", "S", "J", approach_km), _link("d", "J", "N", exit_km)]
    splits = [{"from_link_id": "a", "to_link_id": "d", "share": 0.0},
              {"from_link_id": "c", "to_link_id": "b", "share": 0.0}]
    if extra_exit:
        nodes.append({"node_id": "X"})
        links.append(_link("x", "J", "X", exit_km))
        splits.append({"from_link_id": "a", "to_link_id": "x", "share": 0.0})
    if south_turns:
        splits = [s for s in splits if s["from_link_id"] != "c"]
        splits += [{"from_link_id": "c", "to_link_id": k, "share": v} for k, v in south_turns.items()]
    demand = []
    for o, v in (("W", v_west), ("S", v_south)):
        if v > 0:
            demand.append({"origin_node_id": o, "destination_node_id": "E" if o == "W" else "N",
                           "profile": {"minutes": [0.0, minutes], "veh_h": [v, v]}})
    return from_dict({
        "ripple_scenario": "0.2", "name": "isolated signalised junction", "config": dict(UNITS),
        "node": nodes, "link": links, "demand": demand,
        "behaviour": {"model": "fixed_splits", "splits": splits},
        "levers": [{"lever_id": "J", "type": "signal", "node_id": "J",
                    "stages": [{"stage_id": "west", "link_ids": ["a"]}, {"stage_id": "south", "link_ids": ["c"]}],
                    "intergreen_s": intergreen_s, "min_green_s": min_green_s}],
    })


# --------------------------------------------------------------------------- Kouvelas-type 2x2 grid
# Demands per route (veh/h): row 1 eastbound, row 2 westbound, column 1
# southbound, column 2 northbound. In D1 the rows are heavy, in D2 the
# columns, so the fixed-time plan built for one cannot carry the other.
D1 = {"row1": 900.0, "row2": 800.0, "col1": 450.0, "col2": 400.0}
D2 = {"row1": 450.0, "row2": 400.0, "col1": 900.0, "col2": 800.0}
ROUTES = {  # route -> (origin, entry link, internal link, exit link, destination)
    "row1": ("W1", "L1", "L2", "L3", "E1"), "row2": ("E2", "L4", "L5", "L6", "W2"),
    "col1": ("N1", "L7", "L8", "L9", "S1"), "col2": ("S2", "L10", "L11", "L12", "N2"),
}
JUNCTIONS = {  # junction -> (EW incoming link, NS incoming link)
    "J11": ("L1", "L7"), "J12": ("L2", "L11"), "J21": ("L5", "L8"), "J22": ("L4", "L10"),
}


def kouvelas_grid(first: dict = D1, second: dict | None = D2, hour_min: float = 60.0, link_km: float = 0.3,
                  cycle_s: float = 62.0, intergreen_s: float = 5.0, min_green_s: float = 5.0) -> dict:
    """After Kouvelas et al. (2014): 4 junctions, 12 one-way links, straight
    movements only, 2 stages (EW, NS) per junction. Demand ``first`` for an
    hour, then ``second`` for an hour (or none)."""
    ends = {"L1": ("W1", "J11"), "L2": ("J11", "J12"), "L3": ("J12", "E1"),
            "L4": ("E2", "J22"), "L5": ("J22", "J21"), "L6": ("J21", "W2"),
            "L7": ("N1", "J11"), "L8": ("J11", "J21"), "L9": ("J21", "S1"),
            "L10": ("S2", "J22"), "L11": ("J22", "J12"), "L12": ("J12", "N2")}
    xy = {"J11": (0, 1), "J12": (1, 1), "J21": (0, 0), "J22": (1, 0), "W1": (-1, 1), "E1": (2, 1), "E2": (2, 0),
          "W2": (-1, 0), "N1": (0, 2), "S1": (0, -1), "S2": (1, -1), "N2": (1, 2)}
    nodes = [{"node_id": n, "x_coord": x * link_km, "y_coord": y * link_km} for n, (x, y) in xy.items()]
    links = [_link(l, a, b, link_km) for l, (a, b) in ends.items()]
    nxt = {r[1]: r[2] for r in ROUTES.values()} | {r[2]: r[3] for r in ROUTES.values()}
    splits = []
    for j, ins in JUNCTIONS.items():
        outs = [l for l, (a, _) in ends.items() if a == j]
        for i in ins:
            splits += [{"from_link_id": i, "to_link_id": o, "share": 0.0} for o in outs if o != nxt[i]]
    demand = []
    for name, (o, *_, d) in ROUTES.items():
        if second is None:
            prof = {"minutes": [0.0, hour_min], "veh_h": [first[name]] * 2}
        else:
            prof = {"minutes": [0.0, hour_min - 1e-3, hour_min, 2 * hour_min],
                    "veh_h": [first[name], first[name], second[name], second[name]]}
        demand.append({"origin_node_id": o, "destination_node_id": d, "profile": prof})
    levers = [{"lever_id": j, "type": "signal", "node_id": j,
               "stages": [{"stage_id": "EW", "link_ids": [ew]}, {"stage_id": "NS", "link_ids": [ns]}],
               "intergreen_s": intergreen_s, "min_green_s": min_green_s, "cycle_s": cycle_s}
              for j, (ew, ns) in JUNCTIONS.items()]
    return from_dict({"ripple_scenario": "0.2", "name": "Kouvelas-type 2x2 signal grid", "config": dict(UNITS),
                      "description": "After Kouvelas, Lioris, Fayazi and Varaiya (2014, TRR 2421): 4 junctions, "
                                     "12 one-way links, straight movements, 2 stages; see "
                                     "docs/signals-literature-and-plan.md.",
                      "node": nodes, "link": links, "demand": demand,
                      "behaviour": {"model": "fixed_splits", "splits": splits}, "levers": levers})


def kouvelas_plan(demand: dict, cycle_s: float = 62.0, intergreen_s: float = 5.0) -> dict[str, list[float]]:
    """Fixed-time plan for one demand: per junction, Webster's split of the
    cycle's green in proportion to the stages' flow ratios, whole seconds."""
    from .signals import webster_greens

    route_of = {r[1]: n for n, r in ROUTES.items()} | {r[2]: n for n, r in ROUTES.items()}
    plans = {}
    for j, (ew, ns) in JUNCTIONS.items():
        g = webster_greens([demand[route_of[ew]] / 1800.0, demand[route_of[ns]] / 1800.0], cycle_s, intergreen_s)
        g0 = float(round(g[0]))
        plans[j] = [g0, cycle_s - 2 * intergreen_s - g0]
    return plans


# --------------------------------------------------------------------------- congested 3x3 city grid
TURNS = {"through": 0.8, "left": 0.1, "right": 0.1}
SIDES = {"N": (-1, 0), "S": (1, 0), "W": (0, -1), "E": (0, 1)}  # side -> (dr, dc) of the neighbour there
OPPOSITE = {"N": "S", "S": "N", "W": "E", "E": "W"}
LEFT_OF = {"N": "E", "S": "W", "W": "N", "E": "S"}  # coming from side X, a left turn leaves towards this side
EW_PROFILE = ([0.0, 10.0, 40.0, 50.0, 80.0], [0.4, 1.0, 1.0, 0.4, 0.4])  # EW entries peak in minutes 10-40
NS_PROFILE = ([0.0, 30.0, 40.0, 70.0, 80.0], [0.4, 0.4, 1.0, 1.0, 0.4])  # NS entries peak in minutes 40-70


def _jid(r, c):
    return f"J{r}{c}"


def city_grid(base_veh_h: float, n: int = 3, block_km: float = 0.2, entry_km: float = 0.3,
              intergreen_s: float = 5.0, min_green_s: float = 7.0, arterial: float = 1.5) -> dict:
    """An n x n grid of two-way, one-lane streets (1,800 veh/h, 50 km/h,
    150 veh/km), every junction signalised with two stages (EW approaches,
    NS approaches). Turning fractions: through 0.8, left 0.1, right 0.1, no
    U-turns; at the edge, an entry and an exit link per outward side.
    Demand: ``base_veh_h`` at the peak on every entry, ``arterial`` times
    that on the middle row's east and west entries; EW entries peak in
    minutes 10-40 and NS entries in minutes 40-70 of an 80-minute demand
    (declared in docs/signals-literature-and-plan.md before any run)."""
    nodes, links, splits, demand, levers = [], [], [], [], []
    inc = {}  # (junction, side the vehicles come from) -> link id
    out = {}  # (junction, side they leave towards) -> link id
    for r in range(n):
        for c in range(n):
            nodes.append({"node_id": _jid(r, c), "x_coord": c * block_km, "y_coord": -r * block_km})
    for r in range(n):
        for c in range(n):
            j = _jid(r, c)
            for side, (dr, dc) in SIDES.items():
                rr, cc = r + dr, c + dc
                if 0 <= rr < n and 0 <= cc < n:
                    k = _jid(rr, cc)
                    lid = f"{j}-{k}"
                    links.append(_link(lid, j, k, block_km))
                    out[(j, side)] = lid
                    inc[(k, OPPOSITE[side])] = lid
                else:  # an edge: entry from outside and exit to outside on this side
                    o, d = f"O{j}{side}", f"D{j}{side}"
                    x, y = c * block_km + dc * entry_km, -r * block_km - dr * entry_km
                    nodes += [{"node_id": o, "x_coord": x, "y_coord": y}, {"node_id": d, "x_coord": x, "y_coord": y}]
                    links += [_link(f"in{j}{side}", o, j, entry_km), _link(f"out{j}{side}", j, d, entry_km)]
                    inc[(j, side)], out[(j, side)] = f"in{j}{side}", f"out{j}{side}"
                    ew = side in ("W", "E")
                    peak = base_veh_h * (arterial if ew and r == n // 2 else 1.0)
                    minutes, f = EW_PROFILE if ew else NS_PROFILE
                    # fixed splits route the vehicles; UNsim wants a destination per row
                    demand.append({"origin_node_id": o, "destination_node_id": _far_exit(r, c, side, n),
                                   "profile": {"minutes": minutes, "veh_h": [peak * x for x in f]}})
    for r in range(n):
        for c in range(n):
            j = _jid(r, c)
            for side in SIDES:
                i = inc[(j, side)]
                moves = {OPPOSITE[side]: TURNS["through"], LEFT_OF[side]: TURNS["left"],
                         OPPOSITE[LEFT_OF[side]]: TURNS["right"], side: 0.0}
                rest = OPPOSITE[side]  # the through share is the remainder
                splits += [{"from_link_id": i, "to_link_id": out[(j, s)], "share": f}
                           for s, f in moves.items() if s != rest]
            levers.append({"lever_id": j, "type": "signal", "node_id": j,
                           "stages": [{"stage_id": "EW", "link_ids": [inc[(j, "W")], inc[(j, "E")]]},
                                      {"stage_id": "NS", "link_ids": [inc[(j, "N")], inc[(j, "S")]]}],
                           "intergreen_s": intergreen_s, "min_green_s": min_green_s})
    return from_dict({"ripple_scenario": "0.2", "name": f"{n}x{n} signalised city grid", "config": dict(UNITS),
                      "node": nodes, "link": links, "demand": demand,
                      "behaviour": {"model": "fixed_splits", "splits": splits}, "levers": levers})


def _far_exit(r, c, side, n):
    """The exit on the far side of the grid, straight across from an entry."""
    dr, dc = SIDES[OPPOSITE[side]]
    while 0 <= r + dr < n and 0 <= c + dc < n:
        r, c = r + dr, c + dc
    return f"D{_jid(r, c)}{OPPOSITE[side]}"
