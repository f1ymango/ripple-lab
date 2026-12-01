"""SUMO engine: run Ripple scenario files on Eclipse SUMO (microscopic).

SUMO is Ripple Lab's independent verification engine (roadmap section 4,
L0). This adapter reads the same scenario files as the UNsim engine and
measures the same quantities, so the two can be compared (E2,
docs/e2-engine-agreement.md). It is written for the lab and shares no code
with the 2026 alpha.

What the converter does with a scenario (spec v0.1):

* One SUMO edge per UNsim piece (``link#k`` becomes ``link__k``), so links,
  closures and measurements line up. Ramps keep their scenario length. A
  metered on-ramp is split 50 m before its end by a signal (the meter).
* One passenger type (:class:`VehicleType`, Krauss unless set otherwise);
  its ``tau`` comes from calibration (experiments/e2_engine_agreement.py,
  e2b_sumo_drop.py), ``minGap`` from the scenario's jam density.
* Demand rows become one-minute flows with the same vehicle counts as the
  UNsim engine's per-step demand. ``fixed_splits`` become a route
  distribution per origin; ``dynamic_user_optimum`` uses SUMO's rerouting
  device with the scenario's update interval.
* Optional memory effect (:class:`Memory`): drivers' time gap grows with
  time spent slow, set per vehicle through TraCI.
* ``lane_closure`` events close the rightmost lanes of the affected edges;
  ramp meters are driven through TraCI (one vehicle per green at the
  commanded rate), and controllers see the same :class:`Observation` as on
  UNsim.

Outputs follow UNsim's ``Run``: total time spent counts vehicles on edges and
vehicles waiting to enter, minus each vehicle's free traversal of ramps
(UNsim treats ramps as points); waiting to enter, unfinished trips and
teleports are reported separately. Teleporting is off.

SUMO itself is not a Python dependency: set ``SUMO_HOME`` (tested with
SUMO 1.27.1).
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .engine_unsim import RAMPS, Controller, Engine, Observation
from .scenario import ScenarioError

GATE_M = 50.0  # metered ramps: the signal stands this far before the ramp's end


def sumo_home() -> Path | None:
    home = os.environ.get("SUMO_HOME")
    if home and (Path(home) / "bin").exists():
        return Path(home)
    exe = shutil.which("sumo")
    return Path(exe).resolve().parents[1] if exe else None


def available() -> bool:
    return sumo_home() is not None


def _bin(name: str) -> str:
    home = sumo_home()
    if home is None:
        raise RuntimeError("SUMO not found: set SUMO_HOME")
    exe = home / "bin" / (name + (".exe" if os.name == "nt" else ""))
    return str(exe)


def _traci():
    tools = str(sumo_home() / "tools")
    if tools not in sys.path:
        sys.path.append(tools)
    import traci

    return traci


def version() -> str:
    out = subprocess.run([_bin("sumo"), "--version"], capture_output=True, text=True).stdout
    return out.splitlines()[0].strip() if out else ""


def sid(name: str) -> str:
    """SUMO id of a UNsim piece or node name (SUMO reserves '#')."""
    return name.replace("#", "__")


@dataclass(frozen=True)
class VehicleType:
    """Passenger car. ``min_gap`` from the scenario's jam density:
    1000 / jam - length. ``model`` is SUMO's car-following model (Krauss by
    default); ``extra`` holds further vType attributes as (name, value)
    pairs, e.g. EIDM's ``treaction`` or ``actionStepLength`` (E2b,
    docs/e2b-sumo-capacity-drop.md)."""

    tau: float = 1.0
    min_gap: float = 2.5
    length: float = 5.0
    sigma: float = 0.5
    speed_dev: float = 0.1
    accel: float = 2.6
    decel: float = 4.5
    model: str = "Krauss"
    extra: tuple = ()

    def attrs(self) -> dict[str, str]:
        a = {"carFollowModel": self.model, "accel": str(self.accel), "decel": str(self.decel),
             "sigma": str(self.sigma), "tau": str(self.tau), "minGap": f"{self.min_gap:.4f}",
             "length": str(self.length), "speedDev": str(self.speed_dev)}
        a.update({k: str(v) for k, v in self.extra})
        return a

    @classmethod
    def for_jam(cls, jam_per_lane: float, tau: float, **kw) -> "VehicleType":
        length = kw.pop("length", 5.0)
        return cls(tau=tau, min_gap=1000.0 / jam_per_lane - length, length=length, **kw)


@dataclass(frozen=True)
class Memory:
    """Memory effect (Treiber and Helbing 2003, Phys. Rev. E 68, 046119),
    applied through TraCI. Each driver's subjective level of service lambda
    relaxes to v / v0 with adaptation time ``tau_s``; the vehicle's ``tau``
    becomes T0 [beta + lambda (1 - beta)], T0 being the vehicle type's
    ``tau``. Updated every ``update_s``, rounded to ``quantum_s``. E2b,
    docs/e2b-sumo-capacity-drop.md."""

    beta: float = 1.8
    tau_s: float = 600.0
    update_s: float = 1.0
    quantum_s: float = 0.05

    def gap(self, t0: float, lam: float) -> float:
        return t0 * (self.beta + lam * (1.0 - self.beta))


class SumoEngine:
    """A scenario compiled for SUMO. Build once; :meth:`run` once per seed."""

    def __init__(self, sc: dict, vtype: VehicleType, dt_s: float = 10.0, horizon_s: float | None = None,
                 workdir: str | Path | None = None, step_s: float = 1.0, memory: Memory | None = None):
        self.sc, self.vtype, self.step = sc, vtype, float(step_s)
        self.memory = memory
        self.e = e = Engine(sc, dt_s, horizon_s)  # pieces, demand, splits, events and levers
        self.end_s = e.tsize * e.dt
        self.workdir = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="ripple_sumo_"))
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.duo = e.route_choice != "fix"
        if e.route_choice == "duo_logit":
            raise ScenarioError("SUMO's rerouting device has no logit route choice")
        # levers the engine cannot drive are listed in
        # e.unsupported_levers and simply not used
        self._build()

    # ------------------------------------------------------------------ network
    def _build(self):
        e, sc = self.e, self.sc
        xy = {n["node_id"]: (1000 * n.get("x_coord", 0.0), 1000 * n.get("y_coord", 0.0)) for n in sc["node"]}
        nodes = {nid: (x, y, "priority") for nid, (x, y) in xy.items()}
        edges = []  # (id, from, to, lanes, speed m/s, length m, priority)
        self.edges_of: dict[str, list[str]] = {}  # piece name -> SUMO edges, in order
        self.gate: dict[str, tuple[str, str]] = {}  # lever -> (body edge, tls id)
        metered = {e.piece_of[name].link_id: lever for lever, name in e.meters.items()}
        for l in sc["link"]:
            pcs = e.pieces[l["link_id"]]
            (x0, y0), (x1, y1) = xy[l["from_node_id"]], xy[l["to_node_id"]]
            ends = [l["from_node_id"]] + [f"{l['link_id']}#n{k}" for k in range(1, len(pcs))] + [l["to_node_id"]]
            for k in range(1, len(pcs)):
                f = k / len(pcs)
                nodes[sid(ends[k])] = (x0 + f * (x1 - x0), y0 + f * (y1 - y0), "priority")
            ramp = l.get("facility_type") in RAMPS
            prio = 1 if ramp else 3
            for k, pc in enumerate(pcs):
                v = pc.free_speed / 3.6
                length = 1000 * (float(l["length"]) if ramp else pc.length_km)
                a, b = sid(ends[k]), sid(ends[k + 1])
                if l["link_id"] in metered:
                    lever = metered[l["link_id"]]
                    m = sid(f"{l['link_id']}#meter")
                    f = (length - GATE_M) / length
                    nodes[m] = (x0 + f * (x1 - x0), y0 + f * (y1 - y0), "traffic_light")
                    edges += [(sid(pc.name), a, m, pc.lanes, v, length - GATE_M, prio),
                              (sid(pc.name) + "__gate", m, b, pc.lanes, v, GATE_M, prio)]
                    self.edges_of[pc.name] = [sid(pc.name), sid(pc.name) + "__gate"]
                    self.gate[lever] = (sid(pc.name), m)
                else:
                    edges.append((sid(pc.name), a, b, pc.lanes, v, length, prio))
                    self.edges_of[pc.name] = [sid(pc.name)]
        # every merge (roads or on-ramps) alternates vehicles lane by lane
        # (zipper): per lane, the same share UNsim's merge gives (3 mainline
        # lanes : 1 ramp lane = merge priority 0.75)
        n_in: dict[str, int] = {}
        for l in sc["link"]:
            n_in[l["to_node_id"]] = n_in.get(l["to_node_id"], 0) + 1
        for nid, k in n_in.items():
            if k >= 2:
                x, y, _ = nodes[nid]
                nodes[nid] = (x, y, "zipper")
        self.edge_len = {eid: length for eid, _, _, _, _, length, _ in edges}
        self.edge_lanes = {eid: lanes for eid, _, _, lanes, _, _, _ in edges}
        self.edge_speed = {eid: v for eid, _, _, _, v, _, _ in edges}

        root = ET.Element("nodes")
        for nid, (x, y, kind) in nodes.items():
            ET.SubElement(root, "node", id=sid(nid), x=f"{x:.2f}", y=f"{y:.2f}", type=kind)
        ET.ElementTree(root).write(self.workdir / "net.nod.xml")
        root = ET.Element("edges")
        for eid, a, b, lanes, v, length, prio in edges:
            ET.SubElement(root, "edge", id=eid, attrib={"from": a, "to": b}, numLanes=str(lanes),
                          speed=f"{v:.4f}", length=f"{length:.2f}", priority=str(prio))
        ET.ElementTree(root).write(self.workdir / "net.edg.xml")
        # road-to-road splits: every incoming lane reaches every branch (UNsim's
        # diverge has no lanes); off-ramps keep netconvert's right-lane default
        root = ET.Element("connections")
        for node, outs in e.out_links.items():
            roads = [o for o in outs if e.links[o].get("facility_type") not in RAMPS]
            if len(roads) < 2:
                continue
            for i_link in e.in_links[node]:
                last = self.edges_of[e.pieces[i_link][-1].name][-1]
                for o in roads:
                    first = self.edges_of[e.pieces[o][0].name][0]
                    n_out = self.edge_lanes[first]
                    for lane in range(self.edge_lanes[last]):
                        ET.SubElement(root, "connection", attrib={"from": last, "to": first, "fromLane": str(lane),
                                                                  "toLane": str(min(lane, n_out - 1))})
        ET.ElementTree(root).write(self.workdir / "net.con.xml")
        out = subprocess.run([_bin("netconvert"), "--node-files", "net.nod.xml", "--edge-files", "net.edg.xml",
                              "--connection-files", "net.con.xml",
                              "--output-file", "net.net.xml", "--no-turnarounds", "true",
                              "--offset.disable-normalization", "true", "--no-warnings", "true"],
                             cwd=self.workdir, capture_output=True, text=True)
        if out.returncode != 0:
            raise RuntimeError(f"netconvert failed: {out.stderr}")
        self._routes()
        self._additional()

    def _paths(self, origin: str) -> list[tuple[list[str], float]]:
        """Fixed splits: every path from an origin node to a sink, as SUMO
        edges, with the product of the split shares."""
        e = self.e
        out_links = e.out_links
        paths = []

        def walk(node, edges_so_far, p):
            outs = out_links[node]
            if not outs:
                paths.append((edges_so_far, p))
                return
            ratios = e.diverge.get(node)
            for l in outs:
                share = ratios[e.pieces[l][0].name] if ratios else 1.0
                if share <= 0:
                    continue
                ed = [x for pc in e.pieces[l] for x in self.edges_of[pc.name]]
                walk(e.links[l]["to_node_id"], edges_so_far + ed, p * share)

        walk(origin, [], 1.0)
        return paths

    def _routes(self):
        e, vt = self.e, self.vtype
        vmax = max(pc.free_speed for pc in e.all_pieces) / 3.6
        root = ET.Element("routes")
        ET.SubElement(root, "vType", id="car", maxSpeed=f"{vmax * 1.3:.3f}", **vt.attrs())
        if not self.duo:
            for o in e.origin_nodes:
                dist = ET.SubElement(root, "routeDistribution", id=f"dist_{sid(o)}")
                for i, (edges, p) in enumerate(self._paths(o)):
                    ET.SubElement(dist, "route", id=f"r_{sid(o)}_{i}", edges=" ".join(edges), probability=f"{p:.9f}")
        per_min = int(round(60 / e.dt))
        flows = []
        for j, (o, dest, rate) in enumerate(e.origins):
            n = len(rate) // per_min
            for m in range(n):
                vph = float(rate[m * per_min:(m + 1) * per_min].mean() * 3600)
                if vph <= 0:
                    continue
                attrs = {"id": f"{sid(o)}_F_{j}_{m}", "type": "car", "begin": f"{60 * m}", "end": f"{60 * (m + 1)}",
                         "vehsPerHour": f"{vph:.6f}", "departSpeed": "max", "departLane": "free"}
                if self.duo:
                    attrs.update(fromJunction=sid(o), toJunction=sid(dest))
                else:
                    attrs["route"] = f"dist_{sid(o)}"
                flows.append((60 * m, attrs))
        for _, attrs in sorted(flows, key=lambda f: f[0]):
            ET.SubElement(root, "flow", attrs)
        ET.ElementTree(root).write(self.workdir / "routes.rou.xml")

    def _additional(self):
        e = self.e
        root = ET.Element("additional")
        ET.SubElement(root, "edgeData", id="ed", file="edges.out.xml", period="60", excludeEmpty="false")
        # which side a closure prefers: rightmost lanes (an incident) unless the
        # event says rpl_side "left" (the ripple map's capacity levers); either
        # way, never a set of lanes that cuts a connection (_lanes_to_close)
        side = {}
        for ev in self.sc.get("events", []):
            for pc in e.pieces_on(ev):
                side[(pc.name, 60.0 * ev["start_min"], 60.0 * ev["end_min"])] = ev.get("rpl_side", "right")
        conns = self._connections()
        self.closed_lanes = {}
        for i, (name, start, end, lanes_open) in enumerate(e.closures):
            pc = e.piece_of[name]
            n_close = pc.lanes - lanes_open
            for eid in self.edges_of[name]:
                lanes = self._lanes_to_close(eid, pc.lanes, n_close, side.get((name, start, end), "right"), conns)
                self.closed_lanes[eid] = lanes
                rr = ET.SubElement(root, "rerouter", id=f"close_{i}_{eid}", edges=eid)
                iv = ET.SubElement(rr, "interval", begin=f"{start:.1f}", end=f"{end:.1f}")
                for lane in lanes:
                    ET.SubElement(iv, "closingLaneReroute", id=f"{eid}_{lane}", disallow="all")
        ET.ElementTree(root).write(self.workdir / "extra.add.xml")

    def _connections(self) -> list[tuple[str, str, int, int]]:
        """(from edge, to edge, from lane, to lane) of every non-internal connection."""
        tree = ET.parse(self.workdir / "net.net.xml")
        return [(c.get("from"), c.get("to"), int(c.get("fromLane")), int(c.get("toLane")))
                for c in tree.getroot().iter("connection") if not c.get("from", "").startswith(":")]

    @staticmethod
    def _lanes_to_close(eid: str, n_lanes: int, n_close: int, side: str, conns) -> list[int]:
        """Which lanes of edge ``eid`` to close: ``n_close`` lanes from the
        preferred side (SUMO numbers lanes from the right), unless that would
        leave a connection to a next edge, or from a previous edge, with no open
        lane; then the other side, then any other set. A lane closure must
        never cut a movement: SUMO would re-route around it, turning the lane
        closure into a turn ban (ripple-map-v1.md, changes after declaring)."""
        from itertools import combinations

        right, left = list(range(n_close)), list(range(n_lanes - n_close, n_lanes))
        order = [left, right] if side == "left" else [right, left]
        order += [list(c) for c in combinations(range(n_lanes), n_close) if list(c) not in order]
        out_by: dict[str, set[int]] = {}
        in_by: dict[str, set[int]] = {}
        for f, t, fl, tl in conns:
            if f == eid:
                out_by.setdefault(t, set()).add(fl)
            if t == eid:
                in_by.setdefault(f, set()).add(tl)
        for lanes in order:
            shut = set(lanes)
            if all(s - shut for s in out_by.values()) and all(s - shut for s in in_by.values()):
                return lanes
        return order[0]  # every choice cuts something; keep the preferred side

    # ------------------------------------------------------------------ running
    def _cmd(self, seed: int, tag: str, reroute: bool | None = None) -> list[str]:
        cmd = [_bin("sumo"), "--net-file", "net.net.xml", "--route-files", "routes.rou.xml",
               "--additional-files", "extra.add.xml", "--begin", "0", "--end", f"{self.end_s:.0f}",
               "--step-length", f"{self.step}", "--seed", str(seed), "--time-to-teleport", "-1",
               "--summary-output", f"summary_{tag}.xml", "--statistic-output", f"stats_{tag}.xml",
               "--no-step-log", "true", "--log", f"log_{tag}.txt", "--collision.action", "warn"]
        if self.duo and (reroute is None or reroute):
            k = int(round(float(self.sc["behaviour"].get("update_interval_s", 300))))
            cmd += ["--junction-taz", "true", "--device.rerouting.probability", "1",
                    "--device.rerouting.period", str(k), "--device.rerouting.adaptation-interval", "10",
                    "--device.rerouting.adaptation-steps", str(max(1, k // 10))]
        return cmd

    def run(self, seed: int = 0, controller: Controller | None = None, control_period_s: float = 60.0,
            meter_rates: dict[str, float] | None = None, speed_limits: dict[str, float] | None = None,
            record_routes: bool = False, routes: dict | None = None) -> "SumoRun":
        """One run. ``meter_rates`` fixes meter rates (veh/h) and
        ``speed_limits`` speed limits (km/h) by lever_id; ``controller``
        (e.g. ALINEA via CorridorBridge) sets either every control period.
        Meters not set stay open; areas not limited keep their free speed.

        ``record_routes``: keep each vehicle's departure and final route in
        ``SumoRun.routes`` (vehicle id -> (depart s, [edge ids])).
        ``routes``: replay such routes instead of the scenario's demand, with
        rerouting off (the ripple map's instant mode)."""
        tag = f"s{seed}_{os.getpid()}_{time.time_ns() % 10**9}"
        # edgeData file per run
        add = (self.workdir / "extra.add.xml").read_text().replace('file="edges.out.xml"', f'file="edges_{tag}.xml"')
        (self.workdir / f"extra_{tag}.add.xml").write_text(add)
        cmd = self._cmd(seed, tag, reroute=None if routes is None else False)
        cmd[cmd.index("extra.add.xml")] = f"extra_{tag}.add.xml"
        if routes is not None:
            self._write_routes(routes, f"routes_{tag}.rou.xml")
            cmd[cmd.index("routes.rou.xml")] = f"routes_{tag}.rou.xml"
            if "--junction-taz" in cmd:
                i = cmd.index("--junction-taz")
                del cmd[i:i + 2]
        if record_routes:
            cmd += ["--vehroute-output", f"vr_{tag}.xml"]
        t0 = time.perf_counter()
        released: dict[str, int] = {}
        if controller is None and not meter_rates and not speed_limits and self.memory is None:
            out = subprocess.run(cmd, cwd=self.workdir, capture_output=True, text=True)
            if out.returncode != 0:
                raise RuntimeError(f"sumo failed: {out.stderr[-2000:]}")
        else:
            released = self._run_traci(cmd, controller, control_period_s, meter_rates or {}, tag,
                                       speed_limits or {})
        seconds = time.perf_counter() - t0
        run = SumoRun.read(self, tag, seed, seconds, released)
        if record_routes:
            run.routes = self._read_routes(self.workdir / f"vr_{tag}.xml", self._flow_table())
        for f in self.workdir.glob(f"*_{tag}*"):
            f.unlink()
        return run

    def _write_routes(self, routes: dict, name: str) -> None:
        """A route file of single vehicles on given routes (same vType)."""
        root = ET.Element("routes")
        vt = ET.parse(self.workdir / "routes.rou.xml").getroot().find("vType")
        root.append(vt)
        valid = {x for es in self.edges_of.values() for x in es}
        for vid, (depart, edges) in sorted(routes.items(), key=lambda kv: kv[1][0]):
            if not all(x in valid for x in edges):
                raise ScenarioError(f"vehicle {vid}: its route uses an edge this network does not have")
            v = ET.SubElement(root, "vehicle", id=vid, type="car", depart=f"{depart:.2f}", departSpeed="max",
                              departLane="free")
            ET.SubElement(v, "route", edges=" ".join(edges))
        ET.ElementTree(root).write(self.workdir / name)

    def _flow_table(self) -> dict:
        """Flow id -> (begin s, vehicles per hour), from the scenario's route file."""
        root = ET.parse(self.workdir / "routes.rou.xml").getroot()
        return {f.get("id"): (float(f.get("begin")), float(f.get("vehsPerHour"))) for f in root.findall("flow")}

    @staticmethod
    def _read_routes(path, flows: dict) -> dict:
        """Vehicle id -> (intended departure s, edges of its last route) from a
        vehroute file. The vehroute file gives the actual departure, after any
        wait to enter; the intended one is rebuilt from the flow (SUMO spaces a
        vehsPerHour flow's vehicles evenly from its begin), so a replay keeps
        the wait to enter."""
        out = {}
        for _, el in ET.iterparse(path):
            if el.tag == "vehicle":
                rs = el.findall("route") or el.findall("routeDistribution/route")
                vid = el.get("id")
                if rs:
                    fid, _, k = vid.rpartition(".")
                    if fid in flows and k.isdigit():
                        begin, vph = flows[fid]
                        depart = begin + int(k) * 3600.0 / vph
                    else:
                        depart = float(el.get("depart"))
                    out[vid] = (depart, rs[-1].get("edges").split())
                el.clear()
        return out

    def _run_traci(self, cmd, controller, period, fixed, tag, fixed_limits=None) -> dict[str, int]:
        traci = _traci()
        cwd = os.getcwd()
        os.chdir(self.workdir)
        try:
            traci.start(cmd, label=tag)
            conn = traci.getConnection(tag)
            e = self.e
            cap = {lv: e.piece_of[name].lanes * e.piece_of[name].lane_capacity for lv, name in e.meters.items()}
            rate = {lv: fixed.get(lv, cap[lv]) for lv in e.meters}
            tokens = {lv: 0.0 for lv in e.meters}
            green = {lv: None for lv in e.meters}
            released = {lv: 0 for lv in e.meters}
            shown = {}
            next_control = 0.0
            limits = {**e.no_limits(), **(fixed_limits or {})}
            edge_speed: dict[str, float] = {}  # m/s currently set on limited edges

            def apply_limits():
                limited = e.limits_by_piece(limits)
                for names in e.speed_levers.values():
                    for name in names:
                        v = min(limited.get(name, e.piece_of[name].free_speed), e.piece_of[name].free_speed) / 3.6
                        for x in self.edges_of[name]:
                            if abs(edge_speed.get(x, self.edge_speed[x]) - v) > 1e-9:
                                conn.edge.setMaxSpeed(x, v)
                                edge_speed[x] = v

            apply_limits()
            mem = self.memory
            if mem is not None:
                from traci import constants as tc

                v0 = max(pc.free_speed for pc in e.all_pieces) / 3.6
                t0_gap = self.vtype.tau
                alpha = 1.0 - math.exp(-mem.update_s / mem.tau_s)
                lam: dict[str, float] = {}
                cur: dict[str, float] = {}
                next_mem = 0.0
            while conn.simulation.getTime() < self.end_s:
                t = conn.simulation.getTime()
                if controller is not None and t >= next_control - 1e-9:
                    acts = controller(self.observe(conn, t))
                    for lv, r in acts.items():
                        if lv in rate:
                            rate[lv] = float(np.clip(r, 0.0, cap[lv]))
                        elif lv in limits:
                            limits[lv] = float(r)
                    apply_limits()
                    next_control += period
                for lv, (body, tls) in self.gate.items():
                    if rate[lv] >= cap[lv] - 1e-6:  # open
                        state, green[lv] = "G", None
                    else:
                        tokens[lv] = min(tokens[lv] + rate[lv] * self.step / 3600, 1.0)
                        lane = f"{body}_0"
                        ids = conn.lane.getLastStepVehicleIDs(lane)
                        if green[lv] is not None and green[lv] not in ids:
                            green[lv] = None
                            released[lv] += 1
                        if green[lv] is None and tokens[lv] >= 1.0 - 1e-9 and ids:
                            lead = max(ids, key=conn.vehicle.getLanePosition)
                            if conn.vehicle.getLanePosition(lead) > self.edge_len[body] - 30:
                                green[lv] = lead
                                tokens[lv] -= 1.0
                        state = "G" if green[lv] is not None else "r"
                    if shown.get(lv) != state:
                        conn.trafficlight.setRedYellowGreenState(tls, state)
                        shown[lv] = state
                conn.simulationStep()
                if mem is not None:
                    for vid in conn.simulation.getDepartedIDList():
                        conn.vehicle.subscribe(vid, [tc.VAR_SPEED])
                        lam[vid], cur[vid] = 1.0, t0_gap
                    for vid in conn.simulation.getArrivedIDList():
                        lam.pop(vid, None)
                        cur.pop(vid, None)
                    if conn.simulation.getTime() >= next_mem - 1e-9:
                        next_mem += mem.update_s
                        for vid, res in conn.vehicle.getAllSubscriptionResults().items():
                            if vid not in lam:
                                continue
                            l_ = lam[vid] + alpha * (min(res[tc.VAR_SPEED] / v0, 1.0) - lam[vid])
                            lam[vid] = l_
                            g = round(mem.gap(t0_gap, l_) / mem.quantum_s) * mem.quantum_s
                            if abs(g - cur[vid]) > 1e-9:
                                conn.vehicle.setTau(vid, g)
                                cur[vid] = g
            conn.close()
        finally:
            os.chdir(cwd)
        return released

    def observe(self, conn, t: float) -> Observation:
        """The oracle observation UNsim controllers see, measured in SUMO."""
        e = self.e
        density = {}
        for pc in e.all_pieces:
            if pc.facility in RAMPS:
                continue
            n = sum(conn.edge.getLastStepVehicleNumber(x) for x in self.edges_of[pc.name])
            density[pc.name] = n / pc.length_km / pc.lanes
        pending: dict[str, int] = {}
        for vid in conn.simulation.getPendingVehicles():
            o = vid.split("_F_", 1)[0]
            pending[o] = pending.get(o, 0) + 1
        k = min(int(t // e.dt), e.tsize - 1)
        rate_of = {o: r for o, _, r in e.origins}
        waiting, demand = {}, {}
        for lv, name in e.meters.items():
            o = e.ramp_origin_of[lv]
            on_ramp = sum(conn.edge.getLastStepVehicleNumber(x) for x in self.edges_of[name])
            waiting[lv] = float(on_ramp + pending.get(sid(o), 0))
            r = rate_of.get(o)
            demand[lv] = float(r[k] * 3600) if r is not None else 0.0
        return Observation(t, density, waiting, demand)


@dataclass
class SumoRun:
    """One SUMO run, measured per minute. Times in vehicle-hours."""

    engine: SumoEngine
    seed: int
    occupancy: dict  # piece name -> vehicles on it, mean per minute
    inflow: dict  # piece name -> vehicles entering per minute
    outflow: dict  # piece name -> vehicles leaving per minute
    on_road_veh_h: float
    waiting_veh_h: float
    ramp_free_veh_h: float
    unfinished: float
    teleports: int
    released: dict
    seconds: float
    metrics: dict = field(default_factory=dict)
    routes: dict | None = None  # vehicle id -> (depart s, edges), with record_routes
    waiting_series: np.ndarray | None = None  # vehicles waiting to enter, mean per minute

    @classmethod
    def read(cls, se: SumoEngine, tag: str, seed: int, seconds: float, released: dict) -> "SumoRun":
        wd, step = se.workdir, se.step
        running = waiting = 0.0
        unfinished = 0.0
        n_min = int(math.ceil(se.end_s / 60))
        wait_min = np.zeros(n_min)  # vehicles waiting to enter, mean per minute
        for _, el in ET.iterparse(wd / f"summary_{tag}.xml"):
            if el.tag == "step":
                r_, w_ = float(el.get("running")), float(el.get("waiting"))
                running += r_
                waiting += w_
                unfinished = r_ + w_
                m = int(float(el.get("time")) // 60)
                if m < n_min:
                    wait_min[m] += w_ * step / 60
            el.clear()
        names = list(se.edges_of)
        occ = {p: np.zeros(n_min) for p in names}
        inflow = {p: np.zeros(n_min) for p in names}
        outflow = {p: np.zeros(n_min) for p in names}
        piece_of_edge = {x: (p, i, len(es)) for p, es in se.edges_of.items() for i, x in enumerate(es)}
        entered_ramp = 0.0
        ramp_edges = {x for p, es in se.edges_of.items() if se.e.piece_of[p].facility in RAMPS for x in es}
        free_ramp_s = 0.0
        for _, el in ET.iterparse(wd / f"edges_{tag}.xml"):
            if el.tag == "interval":
                m = int(round(float(el.get("begin")) / 60))
                for ed in el.findall("edge"):
                    x = ed.get("id")
                    if x not in piece_of_edge or m >= n_min:
                        continue
                    p, i, n = piece_of_edge[x]
                    occ[p][m] += float(ed.get("sampledSeconds", 0)) / 60
                    if i == 0:
                        inflow[p][m] += float(ed.get("entered", 0)) + float(ed.get("departed", 0))
                    if i == n - 1:
                        outflow[p][m] += float(ed.get("left", 0)) + float(ed.get("arrived", 0))
                    if x in ramp_edges:
                        ent = float(ed.get("entered", 0)) + float(ed.get("departed", 0))
                        free_ramp_s += ent * se.edge_len[x] / se.edge_speed[x]
                        entered_ramp += ent
                el.clear()
        teleports = collisions = 0
        stats = ET.parse(wd / f"stats_{tag}.xml").getroot()
        st = stats.find("teleports")
        if st is not None:
            teleports = int(st.get("total", 0))
        sf = stats.find("safety")
        if sf is not None:
            collisions = int(sf.get("collisions", 0))
        run = cls(se, seed, occ, inflow, outflow, running * step / 3600, waiting * step / 3600,
                  free_ramp_s / 3600, unfinished, teleports, released, seconds)
        run.waiting_series = wait_min
        run.metrics = {"total_time_spent_veh_h": run.on_road_veh_h + run.waiting_veh_h - run.ramp_free_veh_h,
                       "road_veh_h": run.on_road_veh_h - run.ramp_free_veh_h,
                       "waiting_to_enter_veh_h": run.waiting_veh_h, "vehicles_left_at_horizon": unfinished,
                       "teleports": teleports, "collisions": collisions}
        return run

    # ---- the same measurements as engine_unsim.Run, at one-minute resolution
    def _w(self, t0_min, t1_min):
        return int(round(t0_min)), int(round(t1_min))

    def link_inflow_veh_h(self, link_id, t0_min, t1_min):
        a, b = self._w(t0_min, t1_min)
        return float(self.inflow[self.engine.e.pieces[link_id][0].name][a:b].sum() / (b - a) * 60)

    def link_outflow_veh_h(self, link_id, t0_min, t1_min):
        a, b = self._w(t0_min, t1_min)
        return float(self.outflow[self.engine.e.pieces[link_id][-1].name][a:b].sum() / (b - a) * 60)

    def link_vehicles(self, link_id, t0_min, t1_min):
        a, b = self._w(t0_min, t1_min)
        return float(sum(self.occupancy[pc.name][a:b] for pc in self.engine.e.pieces[link_id]).mean())
