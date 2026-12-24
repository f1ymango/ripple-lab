"""OpenStreetMap districts as Ripple scenarios (docs/scenario-generators-plan.md, G2).

``district(key)`` cuts a circle out of a city extract and returns a validated
route-choice scenario (spec v0.2) with generated demand (G3):

1. read the main roads (:data:`CLASSES`) around the centre from the extract;
2. let OSMnx simplify the graph and merge junctions within 15 m;
3. every street the circle cuts becomes an entry and/or an exit;
4. drop streets no entry-exit trip can use (dead ends, unreachable parts);
5. merge links too short for the engine step into their junction, giving
   their lane-km to the links that leave it;
6. fill missing lanes and speeds from :data:`DEFAULTS`; capacity per lane
   always comes from that table.

What was dropped, merged or filled is counted in the scenario's
``rpl_osm`` record. Nothing here is measured traffic: demand is generated.

Map data © OpenStreetMap contributors, ODbL. Extracts and converted districts
stay in ``data/osm/``, outside version control.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

from .generators import BOUNDARY_KM, JAM, demand, fastest_kmh, free_flow_paths, gravity
from .scenario import UNITS, from_dict

DATA = Path(__file__).resolve().parent.parent / "data" / "osm"
STEP_S = 5.0  # the step every district must allow
MIN_SPEED, MAX_SPEED = 20.0, 110.0  # km/h
JOIN_M = 15.0  # junctions closer than this are one junction
DROP = 0.1  # capacity drop

# highway class -> (lanes per direction, free speed km/h, capacity veh/h/lane)
DEFAULTS = {"motorway": (2, 100, 2000), "trunk": (2, 70, 1900), "primary": (2, 50, 1800),
            "secondary": (1, 50, 1800), "tertiary": (1, 40, 1600), "unclassified": (1, 30, 1500)}
CLASSES = tuple(DEFAULTS) + tuple(f"{c}_link" for c in ("motorway", "trunk", "primary", "secondary", "tertiary"))


# --------------------------------------------------------------------------- reading
def _circle_box(lat, lon, km):
    dlat, dlon = km / 111.2, km / (111.2 * math.cos(math.radians(lat)))
    return lon - dlon, lat - dlat, lon + dlon, lat + dlat


def read_roads(pbf: Path, lat: float, lon: float, km: float):
    """The main roads within a box of half-width ``km`` around the centre, as
    a NetworkX graph in OSMnx's format (nodes x, y; directed edges per street)."""
    import networkx as nx
    import osmium

    box = _circle_box(lat, lon, km)
    G = nx.MultiDiGraph(crs="epsg:4326")
    fp = osmium.FileProcessor(str(pbf)).with_locations().with_filter(osmium.filter.KeyFilter("highway"))
    for w in fp:
        if not w.is_way() or w.tags.get("highway") not in CLASSES or w.tags.get("area") == "yes":
            continue
        if w.tags.get("access") in ("no", "private") or w.tags.get("motor_vehicle") in ("no", "private"):
            continue
        pts = [(n.ref, n.lon, n.lat) for n in w.nodes if n.location.valid()]
        if not any(box[0] <= x <= box[2] and box[1] <= y <= box[3] for _, x, y in pts):
            continue
        one = w.tags.get("oneway", "no")
        cls = w.tags["highway"]
        oneway = one in ("yes", "true", "1", "-1", "reverse") or (
            one != "no" and w.tags.get("junction") in ("roundabout", "circular")) or (
            "oneway" not in w.tags and (cls.startswith("motorway") or w.tags.get("junction") in ("roundabout", "circular")))
        if one in ("-1", "reverse"):
            pts = pts[::-1]
        attrs = {"osmid": w.id, "highway": cls, "oneway": oneway}
        for k in ("lanes", "lanes:forward", "lanes:backward", "maxspeed"):
            if k in w.tags:
                attrs[k] = w.tags[k]
        for ref, x, y in pts:
            G.add_node(ref, x=x, y=y)
        for (a, xa, ya), (b, xb, yb) in zip(pts, pts[1:]):
            d = math.dist((xa * math.cos(math.radians(lat)), ya), (xb * math.cos(math.radians(lat)), yb)) * 111200
            G.add_edge(a, b, length=d, reversed=one in ("-1", "reverse"), **attrs)
            if not oneway:
                G.add_edge(b, a, length=d, reversed=True, **attrs)
    return G


# --------------------------------------------------------------------------- attributes
def _numbers(v) -> list[float]:
    out = []
    for s in v if isinstance(v, (list, set, tuple)) else [v]:
        for part in str(s).split(";"):
            m = re.match(r"\s*(\d+(?:\.\d+)?)\s*(mph)?", part)
            if m:
                out.append(float(m.group(1)) * (1.609344 if m.group(2) else 1.0))
    return out


def attributes(d: dict) -> tuple[int, float, float, bool, bool]:
    """(lanes in this direction, free speed, capacity per lane, lanes tagged,
    speed tagged). Where a simplified street mixes values: the smallest class
    and the fewest lanes (its bottleneck) and the mean speed. OSMnx lists mixed
    values in an order that changes from run to run, so none is taken by place."""
    rank = list(DEFAULTS)
    cls = max(d["highway"] if isinstance(d["highway"], list) else [d["highway"]],
              key=lambda c: (rank.index(c.removesuffix("_link")), c))
    ramp = cls.endswith("_link")
    lanes0, speed0, cap = DEFAULTS[cls.removesuffix("_link")]
    if ramp:
        lanes0, speed0 = 1, min(speed0, 60)
    rev = d.get("reversed", False)
    rev = rev[0] if isinstance(rev, list) else rev
    one = d.get("oneway", False)
    one = one[0] if isinstance(one, list) else one
    own = _numbers(d.get("lanes:backward" if rev else "lanes:forward", [])) if not one else []
    total = _numbers(d.get("lanes", []))
    lanes = own or [n if one else max(1, math.floor(n / 2)) for n in total]
    speed = _numbers(d.get("maxspeed", []))
    v = float(np.mean(speed)) if speed else float(speed0)
    v = min(max(5 * round(v / 5), MIN_SPEED), MAX_SPEED)
    n = int(min(max(min(lanes) if lanes else lanes0, 1), 6))
    return n, v, float(min(cap, 1500 if v <= 30 else cap)), bool(lanes), bool(speed)


# --------------------------------------------------------------------------- converting
def convert(G, lat: float, lon: float, radius_m: float, name: str, demand_vc: float = 1.0,
            step_s: float = STEP_S) -> dict:
    """A scenario from the raw road graph (steps 2-6 of the module docstring)."""
    import osmnx as ox

    G = ox.simplify_graph(G)
    G = ox.project_graph(G)
    c = ox.projection.project_geometry(__import__("shapely").Point(lon, lat), to_crs=G.graph["crs"])[0]
    G = ox.consolidate_intersections(G, tolerance=JOIN_M / 2, rebuild_graph=True, dead_ends=True)
    inside = {n for n, d in G.nodes(data=True) if math.dist((d["x"], d["y"]), (c.x, c.y)) <= radius_m}

    # directed links between inside junctions, and where the circle cuts a street
    E, cuts = [], []
    tagged = [0, 0, 0]
    for a, b, d in G.edges(data=True):
        if a not in inside and b not in inside:
            continue
        n, v, cap, tl, ts = attributes(d)
        tagged = [tagged[0] + 1, tagged[1] + tl, tagged[2] + ts]
        e = {"a": a, "b": b, "km": d["length"] / 1000, "lanes": n, "v": v, "cap": cap}
        if a in inside and b in inside:
            E.append(e) if a != b else None
        else:
            cuts.append(e)
    simplified_lane_km = sum(e["km"] * e["lanes"] for e in E)

    # keep what lies on some entry-exit trip
    def useful(E, cuts):
        fwd, back = {}, {}
        for e in E:
            fwd.setdefault(e["a"], set()).add(e["b"])
            back.setdefault(e["b"], set()).add(e["a"])

        def reach(seeds, adj):
            seen, todo = set(seeds), list(seeds)
            while todo:
                for m in adj.get(todo.pop(), ()):
                    if m not in seen:
                        seen.add(m)
                        todo.append(m)
            return seen
        return reach({e["b"] for e in cuts if e["b"] in inside}, fwd) & reach({e["a"] for e in cuts if e["a"] in inside}, back)

    keep = useful(E, cuts)
    E = [e for e in E if e["a"] in keep and e["b"] in keep]
    # a two-way dead end: its only neighbour is one junction and no street leaves the circle there
    while True:
        nb = {}
        for e in E:
            nb.setdefault(e["a"], set()).add(e["b"])
            nb.setdefault(e["b"], set()).add(e["a"])
        gates = {e["b"] for e in cuts} | {e["a"] for e in cuts}
        dead = {n for n, s in nb.items() if len(s) == 1 and n not in gates}
        if not dead:
            break
        E = [e for e in E if e["a"] not in dead and e["b"] not in dead]
    nodes = {n for e in E for n in (e["a"], e["b"])}
    cuts = [e for e in cuts if e["a"] in nodes or e["b"] in nodes]
    kept_lane_km = sum(e["km"] * e["lanes"] for e in E)

    # merge links shorter than one step at their fastest speed (cars or waves) into their junction
    into = {n: n for n in nodes}

    def root(n):
        while into[n] != n:
            n = into[n]
        return n

    def too_short(e):
        return e["km"] * 3600 < fastest_kmh(e["v"], e["cap"], JAM, DROP) * step_s * (1 + 1e-9)

    merged, moved, loops = 0, 0.0, 0
    while True:
        short = [e for e in E if too_short(e)]
        if not short:
            break
        s = min(short, key=lambda e: (e["km"], e["a"], e["b"]))
        a, b = root(s["a"]), root(s["b"])
        into[b] = a
        gone = [e for e in E if {root(e["a"]), root(e["b"])} == {a}]
        E = [e for e in E if e not in gone]
        lane_km = sum(e["km"] * e["lanes"] for e in gone)
        out = [e for e in E if root(e["a"]) == a] or [e for e in E if root(e["b"]) == a]
        if out:
            add = lane_km / sum(e["lanes"] for e in out)
            for e in out:
                e["km"] += add
        merged += len(gone)
        moved += lane_km
        loops += sum(e is not s and not too_short(e) for e in gone)

    # number junctions by position, so the result does not depend on graph order
    pos = {}
    for n in nodes:
        pos.setdefault(root(n), []).append((G.nodes[n]["x"], G.nodes[n]["y"]))
    pos = {r: tuple(np.mean(p, axis=0)) for r, p in pos.items()}
    alive = {root(e[k]) for e in E for k in ("a", "b")}
    order = sorted(alive, key=lambda r: (round(pos[r][1], 1), round(pos[r][0], 1)))
    jid = {r: f"J{i}" for i, r in enumerate(order)}
    xy = lambda p: (round((p[0] - c.x) / 1000, 3), round((p[1] - c.y) / 1000, 3))
    node = [{"node_id": jid[r], "x_coord": xy(pos[r])[0], "y_coord": xy(pos[r])[1]} for r in order]
    link, seen = [], {}

    def add(a, b, e, km):
        k = seen[(a, b)] = seen.get((a, b), -1) + 1
        link.append({"link_id": f"{a}-{b}" + (f"_{k}" if k else ""), "from_node_id": a, "to_node_id": b, "directed": True,
                     "facility_type": "road", "length": round(km, 4), "lanes": e["lanes"], "free_speed": e["v"],
                     "capacity": e["cap"], "rpl_jam_density": JAM})

    for e in sorted(E, key=lambda e: (order.index(root(e["a"])), order.index(root(e["b"])), e["km"])):
        add(jid[root(e["a"])], jid[root(e["b"])], e, math.ceil(e["km"] * 1e4) / 1e4)
    # one entry and one exit per street cut, 0.3 km long, as in the synthetic grids
    place = lambda n: xy((G.nodes[n]["x"], G.nodes[n]["y"]))
    k = 0
    for e in sorted(cuts, key=lambda e: (place(e["b"]), place(e["a"]), e["km"])):
        entering = e["b"] in nodes and root(e["b"]) in alive and e["a"] not in inside
        leaving = e["a"] in nodes and root(e["a"]) in alive and e["b"] not in inside
        if not (entering or leaving):
            continue
        far = place(e["a"] if entering else e["b"])
        end = f"{'O' if entering else 'D'}{k}"
        k += 1
        node.append({"node_id": end, "x_coord": far[0], "y_coord": far[1]})
        j = jid[root(e["b"] if entering else e["a"])]
        add(*((end, j) if entering else (j, end)), e, BOUNDARY_KM)

    sc = {"ripple_scenario": "0.2", "name": name, "config": dict(UNITS), "node": node, "link": link,
          "description": "OSM district (docs/scenario-generators-plan.md, G2); generated demand (G3). "
                         "Map data (c) OpenStreetMap contributors, ODbL.",
          "physics": {"capacity_drop": DROP},
          "behaviour": {"model": "dynamic_user_optimum", "update_interval_s": 300}, "demand": []}
    sc["rpl_osm"] = {"links_read": tagged[0], "lanes_tagged_share": round(tagged[1] / max(tagged[0], 1), 3),
                     "speed_tagged_share": round(tagged[2] / max(tagged[0], 1), 3),
                     "simplified_lane_km": round(simplified_lane_km, 3), "kept_lane_km": round(kept_lane_km, 3),
                     "short_links_merged": merged, "merged_lane_km_moved": round(moved, 3), "loops_dropped": loops,
                     "final_lane_km": round(sum(l["length"] * l["lanes"] for l in link if l["from_node_id"][0] == "J"
                                                and l["to_node_id"][0] == "J"), 3)}
    sc["demand"] = reachable_demand(sc, demand_vc)
    return from_dict(sc)


def reachable_demand(sc: dict, vc: float) -> list[dict]:
    """G3 demand over the pairs a road connects (one-way streets can leave
    some exits out of reach from some entries)."""
    from . import generators as gen

    paths = free_flow_paths(sc)
    w = {(o, d): v for (o, d), v in gravity(sc).items() if d in paths[o][0]}
    keep = gen.gravity
    gen.gravity = lambda _: w
    try:
        return demand(sc, vc)
    finally:
        gen.gravity = keep


# --------------------------------------------------------------------------- districts
def districts() -> dict[str, dict]:
    """The declared districts: key -> {extract, lat, lon, radius_m, split}."""
    path = Path(__file__).resolve().parent.parent / "scenarios" / "osm_districts.json"
    return json.loads(path.read_text(encoding="utf-8"))["districts"]


def district(key: str, demand_vc: float = 1.0, data: Path = DATA) -> dict:
    """A declared district as a scenario; converted once, then cached."""
    d = districts()[key]
    cache = data / "districts" / f"{key}.json"
    if cache.exists():
        sc = json.loads(cache.read_text(encoding="utf-8"))
        if sc["rpl_osm"].get("declared") != d:
            raise ValueError(f"{cache} was built from another declaration; delete it to rebuild")
    else:
        G = read_roads(data / "raw" / f"{d['extract']}.osm.pbf", d["lat"], d["lon"], d["radius_m"] / 1000 + 0.6)
        sc = convert(G, d["lat"], d["lon"], d["radius_m"], key)
        sc["rpl_osm"]["declared"] = d
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(sc), encoding="utf-8")
    if demand_vc != 1.0:
        for row in sc["demand"]:
            row["profile"]["veh_h"] = [v * demand_vc for v in row["profile"]["veh_h"]]
    return from_dict(sc)
