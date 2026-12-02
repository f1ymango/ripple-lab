"""Ripple scenario specification v0.1 and v0.2: load, validate and convert to engines.

A scenario is one JSON file describing a road network, its demand, how
travellers behave, what can happen (events), what can be controlled (levers),
what is being optimised and what is observed. Network fields follow GMNS
(General Modeling Network Specification) names and conventions; fields GMNS
does not have carry an ``rpl_`` prefix. The format is documented in
``docs/scenario-spec.md``.

Converters turn a scenario into inputs for an engine:

* :func:`to_static_network` -> :class:`ripple_lab.network.Network`
  (static assignment and the ripple scan).
* :func:`to_corridor` -> :class:`CorridorScenario` (cell transmission corridor,
  ramp metering and speed-limit control).

Each converter rejects scenarios its engine cannot represent instead of
silently simplifying them.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path

from .control import SpeedLimitLoop
from .corridor import Corridor, Demand, Incident, OffRamp, OnRamp, Profile
from .network import Link, Network

SPEC_VERSION = "0.1"
SPEC_VERSIONS = ("0.1", "0.2")  # v0.2 adds signal levers
UNITS = {"long_length": "km", "short_length": "m", "speed": "km/h", "time": "min", "flow": "veh/h",
         "crs": "local_km"}
FACILITIES = {"freeway", "on_ramp", "off_ramp", "road"}
BEHAVIOURS = ("fixed_splits", "dynamic_user_optimum", "user_equilibrium", "system_optimum")
TRAVEL_TIMES = ("average_density", "multipoint")


class ScenarioError(ValueError):
    pass


# --------------------------------------------------------------------------- loading
def load(path: str | Path, variant: str | None = None) -> dict:
    """Read a scenario file, apply a named variant, and validate it."""
    with open(path, encoding="utf-8") as f:
        return from_dict(json.load(f), variant)


def from_dict(raw: dict, variant: str | None = None) -> dict:
    sc = copy.deepcopy(raw)
    variants = sc.pop("variants", {}) or {}
    if variant is not None:
        if variant not in variants:
            raise ScenarioError(f"unknown variant {variant!r}; have {sorted(variants)}")
        for key, extra in variants[variant].items():
            if isinstance(extra, list):
                sc[key] = list(sc.get(key, [])) + extra
            elif isinstance(extra, dict):
                sc[key] = {**sc.get(key, {}), **extra}
            else:
                sc[key] = extra
        sc["name"] = f"{sc.get('name', '')} [{variant}]"
    validate(sc)
    return sc


def validate(sc: dict) -> None:
    if sc.get("ripple_scenario") not in SPEC_VERSIONS:
        raise ScenarioError(f"ripple_scenario must be one of {SPEC_VERSIONS}")
    if sc.get("config", {}) != UNITS:
        raise ScenarioError(f"config must declare the v0.1 units exactly: {UNITS}")
    nodes = {n["node_id"] for n in sc.get("node", [])}
    if not nodes:
        raise ScenarioError("scenario has no nodes")
    links = {}
    for l in sc.get("link", []):
        for key in ("link_id", "from_node_id", "to_node_id", "directed"):
            if key not in l:
                raise ScenarioError(f"link {l.get('link_id')!r} lacks {key!r}")
        if l["link_id"] in links:
            raise ScenarioError(f"duplicate link_id {l['link_id']!r}")
        if not l["directed"]:
            raise ScenarioError(f"link {l['link_id']!r}: only directed links are supported")
        for end in ("from_node_id", "to_node_id"):
            if l[end] not in nodes:
                raise ScenarioError(f"link {l['link_id']!r}: unknown node {l[end]!r}")
        if l.get("facility_type", "road") not in FACILITIES:
            raise ScenarioError(f"link {l['link_id']!r}: facility_type must be one of {sorted(FACILITIES)}")
        links[l["link_id"]] = l
    for d in sc.get("demand", []):
        for end in ("origin_node_id", "destination_node_id"):
            if d.get(end) is not None and d[end] not in nodes:
                raise ScenarioError(f"demand references unknown node {d[end]!r}")
        if ("veh_h" in d) == ("profile" in d):
            raise ScenarioError("each demand row needs exactly one of 'veh_h' or 'profile'")
    for seg in _segments(sc):
        if seg["link_id"] not in links:
            raise ScenarioError(f"segment references unknown link {seg['link_id']!r}")
        if not 0 <= seg["start_lr"] < seg["end_lr"] <= 1000 * links[seg["link_id"]].get("length", math.inf):
            raise ScenarioError(f"segment on {seg['link_id']!r} lies outside the link")
    behaviour = sc.get("behaviour", {}).get("model")
    if behaviour not in BEHAVIOURS:
        raise ScenarioError(f"behaviour.model must be one of {', '.join(BEHAVIOURS)}")
    if behaviour == "dynamic_user_optimum":
        _validate_duo(sc)
    _validate_signals(sc, links)


def _validate_duo(sc: dict) -> None:
    b = sc["behaviour"]
    unknown = set(b) - {"model", "update_interval_s", "travel_time", "logit_temperature_s"}
    if unknown:
        raise ScenarioError(f"dynamic_user_optimum does not take {sorted(unknown)}")
    if not float(b.get("update_interval_s", 300)) > 0:
        raise ScenarioError("update_interval_s must be positive")
    tt = b.get("travel_time", "average_density")
    if tt not in TRAVEL_TIMES:
        raise ScenarioError(f"travel_time must be one of {', '.join(TRAVEL_TIMES)}")
    if "logit_temperature_s" in b:
        if not float(b["logit_temperature_s"]) > 0:
            raise ScenarioError("logit_temperature_s must be positive")
        if tt != "average_density":
            raise ScenarioError("logit route choice uses the average_density travel time")
    for d in sc.get("demand", []):
        if d.get("destination_node_id") is None:
            raise ScenarioError("dynamic_user_optimum needs a destination_node_id on every demand row")


def _validate_signals(sc: dict, links: dict) -> None:
    """v0.2 ``signal`` levers: stages of incoming links at one node."""
    signals = [lv for lv in sc.get("levers", []) if lv.get("type") == "signal"]
    if signals and sc["ripple_scenario"] == "0.1":
        raise ScenarioError("signal levers need ripple_scenario '0.2'")
    seen_nodes = set()
    for lv in signals:
        node = lv.get("node_id")
        if node in seen_nodes:
            raise ScenarioError(f"node {node!r} has more than one signal lever")
        seen_nodes.add(node)
        incoming = {l for l, d in links.items() if d["to_node_id"] == node}
        stages = lv.get("stages") or []
        if len(stages) < 2:
            raise ScenarioError(f"signal {lv.get('lever_id')!r}: give at least two stages")
        served = [l for st in stages for l in st.get("link_ids", [])]
        if sorted(served) != sorted(incoming) or len(set(served)) != len(served):
            raise ScenarioError(f"signal {lv.get('lever_id')!r}: every incoming link of {node!r} must be in "
                                f"exactly one stage (approach-based phasing)")
        for key in ("intergreen_s", "min_green_s"):
            if not float(lv.get(key, -1)) >= 0:
                raise ScenarioError(f"signal {lv.get('lever_id')!r}: {key} must be given and non-negative")
        if sc.get("behaviour", {}).get("model") != "fixed_splits":
            raise ScenarioError("signals need fixed_splits behaviour (turning fractions) in v0.2")


def _segments(sc: dict):
    for e in sc.get("events", []):
        yield e
    for lever in sc.get("levers", []):
        for key in ("area", "measure"):
            yield from lever.get(key, [])


# --------------------------------------------------------------------------- static
def to_static_network(sc: dict) -> Network:
    """Static assignment network. Every link needs ``rpl_cost`` {a, b, p}."""
    if sc["behaviour"]["model"] not in ("user_equilibrium", "system_optimum"):
        raise ScenarioError("static assignment needs user_equilibrium or system_optimum behaviour")
    links = []
    for l in sc["link"]:
        cost = l.get("rpl_cost")
        if cost is None:
            raise ScenarioError(f"link {l['link_id']!r} lacks rpl_cost for static assignment")
        links.append(Link(l["link_id"], l["from_node_id"], l["to_node_id"], a=cost["a"], b=cost["b"],
                          capacity=l["capacity"] * l.get("lanes", 1), p=cost.get("p", 1.0)))
    demand = {}
    for d in sc.get("demand", []):
        if "veh_h" not in d or d.get("destination_node_id") is None:
            raise ScenarioError("static demand rows need origin, destination and a constant veh_h")
        demand[(d["origin_node_id"], d["destination_node_id"])] = float(d["veh_h"])
    return Network(links=tuple(links), demand=demand)


# --------------------------------------------------------------------------- corridor
@dataclass(frozen=True)
class CorridorScenario:
    corridor: Corridor
    demand: Demand
    incidents: tuple[Incident, ...]
    ramp_meter_measure: dict[int, int]  # ramp cell -> measured cell (ALINEA)
    speed_loops: tuple[SpeedLimitLoop, ...]
    simulate_kwargs: dict
    cells_of_link: dict[str, tuple[int, ...]]


def to_corridor(sc: dict) -> CorridorScenario:
    if sc["behaviour"]["model"] != "fixed_splits":
        raise ScenarioError("the corridor engine needs fixed_splits behaviour")
    phys = sc.get("physics", {})
    cell_km = float(phys.get("cell_length", 0.5))
    links = {l["link_id"]: l for l in sc["link"]}
    main = [l for l in sc["link"] if l.get("facility_type") == "freeway"]
    others = [l for l in sc["link"] if l.get("facility_type") != "freeway"]
    if not main:
        raise ScenarioError("corridor needs freeway links")

    # order the mainline as a single chain
    by_from = {l["from_node_id"]: l for l in main}
    if len(by_from) != len(main):
        raise ScenarioError("mainline branches: two freeway links leave the same node")
    heads = {l["to_node_id"] for l in main}
    sources = [l for l in main if l["from_node_id"] not in heads]
    if len(sources) != 1:
        raise ScenarioError("mainline must be one chain with a single start")
    chain, link = [], sources[0]
    while link is not None:
        chain.append(link)
        link = by_from.get(link["to_node_id"])
    if len(chain) != len(main):
        raise ScenarioError("mainline is not a single connected chain")

    def uniform(key, default=None):
        values = {l.get(key, default) for l in chain}
        if len(values) != 1:
            raise ScenarioError(f"corridor engine needs one {key} for the whole mainline; got {values}")
        return values.pop()

    free_speed = float(uniform("free_speed"))
    lane_capacity = float(uniform("capacity"))
    jam = float(uniform("rpl_jam_density", 150.0))

    lanes: list[int] = []
    cells_of_link: dict[str, tuple[int, ...]] = {}
    boundary_of_node = {chain[0]["from_node_id"]: 0}
    for l in chain:
        n = l["length"] / cell_km
        if abs(n - round(n)) > 1e-9 or round(n) < 1:
            raise ScenarioError(f"link {l['link_id']!r}: length {l['length']} km is not a whole number of "
                                f"{cell_km} km cells")
        first = len(lanes)
        lanes += [int(l["lanes"])] * int(round(n))
        cells_of_link[l["link_id"]] = tuple(range(first, len(lanes)))
        boundary_of_node[l["to_node_id"]] = len(lanes)

    splits = {(s["from_link_id"], s["to_link_id"]): float(s["share"])
              for s in sc["behaviour"].get("splits", [])}
    entering = {l["to_node_id"]: l["link_id"] for l in chain}
    on_ramps, off_ramps, ramp_origin = [], [], {}
    for l in others:
        ft = l.get("facility_type")
        if ft == "on_ramp":
            b = boundary_of_node.get(l["to_node_id"])
            if b is None or b == 0 or b >= len(lanes):
                raise ScenarioError(f"on-ramp {l['link_id']!r} must join an interior mainline node")
            on_ramps.append(OnRamp(cell=b, capacity=l["capacity"] * l.get("lanes", 1),
                                   max_queue=float(l.get("rpl_storage", math.inf))))
            ramp_origin[l["from_node_id"]] = b
        elif ft == "off_ramp":
            b = boundary_of_node.get(l["from_node_id"])
            if b is None or b == 0 or b >= len(lanes):
                raise ScenarioError(f"off-ramp {l['link_id']!r} must leave an interior mainline node")
            key = (entering[l["from_node_id"]], l["link_id"])
            if key not in splits:
                raise ScenarioError(f"off-ramp {l['link_id']!r} needs a split share in behaviour.splits")
            off_ramps.append(OffRamp(cell=b - 1, split=splits[key], capacity=l["capacity"] * l.get("lanes", 1)))
        else:
            raise ScenarioError(f"link {l['link_id']!r}: corridor engine supports freeway, on_ramp, off_ramp")
    on_ramps.sort(key=lambda r: r.cell)
    off_ramps.sort(key=lambda r: r.cell)

    corridor = Corridor(lanes=tuple(lanes), cell_km=cell_km, free_speed=free_speed,
                        lane_capacity=lane_capacity, lane_jam_density=jam,
                        capacity_drop=float(phys.get("capacity_drop", 0.0)),
                        on_ramps=tuple(on_ramps), off_ramps=tuple(off_ramps))

    def profile(d) -> Profile:
        p = d["profile"] if "profile" in d else {"minutes": [0, 0], "veh_h": [d["veh_h"]] * 2}
        return Profile(tuple(float(m) for m in p["minutes"]), tuple(float(v) for v in p["veh_h"]))

    source = chain[0]["from_node_id"]
    mainline, ramp_profiles = None, {}
    for d in sc.get("demand", []):
        if d.get("destination_node_id") is not None:
            raise ScenarioError("corridor demand uses fixed splits: leave destination_node_id null")
        o = d["origin_node_id"]
        if o == source:
            mainline = profile(d)
        elif o in ramp_origin:
            ramp_profiles[ramp_origin[o]] = profile(d)
        else:
            raise ScenarioError(f"demand origin {o!r} is neither the mainline start nor an on-ramp origin")
    if mainline is None:
        raise ScenarioError("no demand at the mainline start")
    zero = Profile((0.0, 0.0), (0.0, 0.0))
    demand = Demand(mainline=mainline, ramps=tuple(ramp_profiles.get(r.cell, zero) for r in on_ramps))

    def cells(seg) -> tuple[int, ...]:
        if seg["link_id"] not in cells_of_link:
            raise ScenarioError(f"segment on {seg['link_id']!r}: corridor segments must be on the mainline")
        if seg.get("ref_node_id", links[seg["link_id"]]["from_node_id"]) != links[seg["link_id"]]["from_node_id"]:
            raise ScenarioError("v0.1 segments are measured from the link's from_node_id")
        start, end = seg["start_lr"] / 1000 / cell_km, seg["end_lr"] / 1000 / cell_km
        if abs(start - round(start)) > 1e-9 or abs(end - round(end)) > 1e-9:
            raise ScenarioError(f"segment on {seg['link_id']!r} does not align with {cell_km} km cells")
        first = cells_of_link[seg["link_id"]][0]
        return tuple(range(first + int(round(start)), first + int(round(end))))

    incidents = []
    for e in sc.get("events", []):
        if e["type"] != "lane_closure":
            raise ScenarioError(f"corridor engine does not support event type {e['type']!r}")
        for c in cells(e):
            incidents.append(Incident(cell=c, start_s=60.0 * e["start_min"], end_s=60.0 * e["end_min"],
                                      lanes_open=int(e["lanes_open"])))

    ramp_cell_of_link = {l["link_id"]: boundary_of_node[l["to_node_id"]]
                         for l in others if l.get("facility_type") == "on_ramp"}
    measure, loops = {}, []
    for lever in sc.get("levers", []):
        if lever["type"] == "ramp_meter":
            if lever["link_id"] not in ramp_cell_of_link:
                raise ScenarioError(f"ramp_meter lever must name an on-ramp link, not {lever['link_id']!r}")
            if lever.get("measure"):
                measured = [c for seg in lever["measure"] for c in cells(seg)]
                if len(measured) != 1:
                    raise ScenarioError("ramp_meter measure must cover exactly one cell")
                measure[ramp_cell_of_link[lever["link_id"]]] = measured[0]
        elif lever["type"] == "speed_limit":
            area = tuple(c for seg in lever["area"] for c in cells(seg))
            measured = tuple(c for seg in lever["measure"] for c in cells(seg))
            loops.append(SpeedLimitLoop(area=area, measure=measured))
        else:
            raise ScenarioError(f"corridor engine does not support lever type {lever['type']!r}")

    kwargs = {}
    if "merge_priority" in phys:
        kwargs["merge_priority"] = float(phys["merge_priority"])
    return CorridorScenario(corridor, demand, tuple(incidents), measure, tuple(loops), kwargs, cells_of_link)
