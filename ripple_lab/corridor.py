"""Motorway corridor: cell transmission model with capacity drop, ramps and incidents.

The corridor is a line of cells (Daganzo, 1994). Each cell has a triangular
fundamental diagram: free speed ``v``, capacity ``Q = lanes * q_lane`` and jam
density ``kj = lanes * k_lane``. A cell sends ``min(v k, Q)`` and receives
``min(Q, w (kj - k))``. When the cell upstream of a boundary is congested
(density above critical, ``Q / v``), the receiving cell accepts at most
``(1 - capacity_drop) * Q``: a queue discharges through its bottleneck below
the bottleneck's free-flow capacity. That is the capacity drop, the mechanism
that makes metering worthwhile: a road kept just below breakdown moves more
vehicles than one allowed to break down. Applying it on the receiving side
also covers merges, where ramp traffic cannot fill the lost capacity.

On-ramps hold queues that count towards total time spent, so metering cannot
hide its cost there. Off-ramps take a fixed share of each cell's outflow with
first-in-first-out behaviour: when the mainline downstream is blocked,
exiting drivers are blocked too, which is how a spreading queue delays people
who never needed the bottleneck. Demand that cannot enter the first cell waits
in an origin queue, also counted.

Units: km, hours for flows (veh/h) and densities in veh/km; time steps in
seconds. Incidents reduce a cell's open lanes, and therefore its capacity,
for a time window; storage (jam density) keeps all physical lanes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class OnRamp:
    cell: int
    capacity: float = 1800.0
    max_queue: float = 120.0  # vehicles the ramp can store before spilling onto streets


@dataclass(frozen=True)
class OffRamp:
    cell: int
    split: float  # share of the cell's outflow that exits here
    capacity: float = 1500.0


@dataclass(frozen=True)
class Incident:
    cell: int
    start_s: float
    end_s: float
    lanes_open: int


@dataclass(frozen=True)
class Corridor:
    lanes: tuple[int, ...]
    cell_km: float = 0.5
    free_speed: float = 100.0
    lane_capacity: float = 2000.0
    lane_jam_density: float = 150.0
    capacity_drop: float = 0.1
    on_ramps: tuple[OnRamp, ...] = ()
    off_ramps: tuple[OffRamp, ...] = ()

    def __post_init__(self) -> None:
        n = len(self.lanes)
        if n < 2 or min(self.lanes) < 1:
            raise ValueError("need at least two cells, each with a lane")
        if not 0 <= self.capacity_drop < 1:
            raise ValueError("capacity_drop must be in [0, 1)")
        on = [r.cell for r in self.on_ramps]
        off = [r.cell for r in self.off_ramps]
        if len(set(on)) != len(on) or len(set(off)) != len(off):
            raise ValueError("at most one on-ramp and one off-ramp per cell")
        if any(not 1 <= c < n for c in on):
            raise ValueError("on-ramps must join cells 1..n-1")
        if any(not 0 <= c < n - 1 for c in off):
            raise ValueError("off-ramps must leave cells 0..n-2")
        if any(not 0 <= r.split < 1 for r in self.off_ramps):
            raise ValueError("off-ramp split must be in [0, 1)")

    @property
    def n_cells(self) -> int:
        return len(self.lanes)

    @property
    def critical_lane_density(self) -> float:
        return self.lane_capacity / self.free_speed

    @property
    def wave_speed(self) -> float:
        return self.lane_capacity / (self.lane_jam_density - self.critical_lane_density)


@dataclass(frozen=True)
class Profile:
    """Piecewise-linear demand (veh/h) over time in minutes; 0 after the last point."""

    minutes: tuple[float, ...]
    veh_h: tuple[float, ...]

    def at(self, t_s: float) -> float:
        t_min = t_s / 60.0
        if t_min > self.minutes[-1]:
            return 0.0
        return float(np.interp(t_min, self.minutes, self.veh_h))

    @property
    def end_s(self) -> float:
        return self.minutes[-1] * 60.0


@dataclass(frozen=True)
class Demand:
    mainline: Profile
    ramps: tuple[Profile, ...]  # one per on-ramp, in Corridor.on_ramps order

    @property
    def end_s(self) -> float:
        return max([self.mainline.end_s] + [p.end_s for p in self.ramps])


@dataclass
class State:
    t_s: float
    lane_density: np.ndarray  # veh/km/lane per cell
    ramp_queue: np.ndarray  # vehicles per on-ramp
    ramp_demand: np.ndarray  # veh/h per on-ramp at this time
    # density / current critical density per cell (incidents and limits included)
    criticality: np.ndarray | None = None


class Controller(Protocol):
    def rates(self, state: State, corridor: Corridor) -> np.ndarray:
        """Metering rate (veh/h) for each on-ramp."""


class SpeedLimitController(Protocol):
    def limits(self, state: State, corridor: Corridor) -> np.ndarray:
        """Speed limit (km/h) for each cell; values >= free speed mean no limit."""


def lane_capacity_at(corridor: Corridor, speed: np.ndarray) -> np.ndarray:
    """Per-lane capacity under a speed limit (triangular diagram).

    The free-flow branch has slope ``speed``; capacity is where it meets the
    unchanged congested branch ``w (kj - k)``. At the free speed this returns
    ``lane_capacity`` exactly.
    """
    w, kj = corridor.wave_speed, corridor.lane_jam_density
    return speed * w * kj / (speed + w)


@dataclass
class Result:
    corridor: Corridor
    dt_s: float
    t_s: np.ndarray
    density: np.ndarray  # (steps, cells) veh/km
    outflow: np.ndarray  # (steps, cells) total veh/h leaving each cell (mainline + exit)
    exit_flow: np.ndarray  # (steps, cells) veh/h leaving by off-ramp
    ramp_queue: np.ndarray  # (steps, ramps) vehicles
    ramp_flow: np.ndarray  # (steps, ramps) veh/h
    meter_rate: np.ndarray  # (steps, ramps) veh/h
    origin_queue: np.ndarray  # (steps,) vehicles
    lanes_open: np.ndarray  # (steps, cells)
    speed_limit: np.ndarray | None = None  # (steps, cells) km/h; free speed = none
    entered: float = 0.0
    left: float = 0.0
    final_vehicles: float = 0.0  # in the system after the last step
    metrics: dict = field(default_factory=dict)

    @property
    def speed(self) -> np.ndarray:
        """Space-mean speed (km/h) per step and cell; free speed where empty."""
        k = self.density
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.where(k > 1e-6, self.outflow / k, self.corridor.free_speed)
        return np.minimum(v, self.corridor.free_speed)


def simulate(
    corridor: Corridor,
    demand: Demand,
    controller: Controller | None = None,
    incidents: tuple[Incident, ...] = (),
    speed_control: SpeedLimitController | None = None,
    dt_s: float = 10.0,
    control_period_s: float = 60.0,
    max_duration_s: float = 8 * 3600.0,
    empty_threshold_veh: float = 0.01,
    merge_priority: float = 0.75,
) -> Result:
    """Run until demand has ended and the corridor (including queues) is empty."""
    h = dt_s / 3600.0
    L = corridor.cell_km
    v, w = corridor.free_speed, corridor.wave_speed
    if v * h > L or w * h > L:
        raise ValueError("time step too long for cell length (CFL condition)")
    if len(demand.ramps) != len(corridor.on_ramps):
        raise ValueError("need one ramp demand profile per on-ramp")

    n = corridor.n_cells
    lanes_phys = np.array(corridor.lanes, dtype=float)
    kj = lanes_phys * corridor.lane_jam_density
    split = np.zeros(n)
    off_cap = np.full(n, np.inf)
    for r in corridor.off_ramps:
        split[r.cell], off_cap[r.cell] = r.split, r.capacity
    ramp_cell = {r.cell: j for j, r in enumerate(corridor.on_ramps)}
    ramp_cap = np.array([r.capacity for r in corridor.on_ramps], dtype=float)

    k = np.zeros(n)
    queue = np.zeros(len(corridor.on_ramps))
    origin = 0.0
    meter = ramp_cap.copy()
    limit = np.full(n, v)
    next_control = 0.0
    entered = left = 0.0
    rec: dict[str, list] = {key: [] for key in (
        "t", "k", "out", "exit", "queue", "rflow", "meter", "origin", "lanes", "limit")}

    t = 0.0
    while True:
        total = k.sum() * L + queue.sum() + origin
        if (t >= demand.end_s and total < empty_threshold_veh) or t >= max_duration_s:
            break

        lanes = lanes_phys.copy()
        for inc in incidents:
            if inc.start_s <= t < inc.end_s:
                lanes[inc.cell] = min(lanes[inc.cell], inc.lanes_open)
        d_main = demand.mainline.at(t)
        d_ramp = np.array([p.at(t) for p in demand.ramps])

        if t >= next_control and (controller is not None or speed_control is not None):
            v_now = np.minimum(v, limit)
            kc_now = lanes * lane_capacity_at(corridor, v_now) / v_now
            state = State(t, k / lanes_phys, queue.copy(), d_ramp, criticality=k / kc_now)
            if controller is not None:
                meter = np.clip(np.asarray(controller.rates(state, corridor), float), 0.0, ramp_cap)
            if speed_control is not None:
                limit = np.clip(np.asarray(speed_control.limits(state, corridor), float), 1.0, v)
            next_control = t + control_period_s
        if controller is None:
            meter = ramp_cap

        v_cell = np.minimum(v, limit)
        Q = lanes * lane_capacity_at(corridor, v_cell)
        kc = Q / v_cell
        send = np.minimum(v_cell * k, Q)
        upstream_congested = np.concatenate(([False], k[:-1] > kc[:-1]))
        recv_cap = np.where(upstream_congested, (1 - corridor.capacity_drop) * Q, Q)
        recv = np.minimum(recv_cap, w * (kj - k))
        ramp_send = np.minimum(np.minimum(queue / h + d_ramp, ramp_cap), meter)

        inflow = np.zeros(n)
        out = np.zeros(n)
        exits = np.zeros(n)
        ramp_flow = np.zeros(len(queue))

        # upstream boundary into cell 0 (no on-ramp allowed there)
        y0 = min(origin / h + d_main, recv[0])
        inflow[0] = y0

        for i in range(n - 1):
            j = i + 1
            b = split[i]
            total_cap = send[i] if b == 0 else min(send[i], off_cap[i] / b)
            s_main = (1 - b) * total_cap
            r_idx = ramp_cell.get(j)
            if r_idx is None:
                y_main, y_ramp = min(s_main, recv[j]), 0.0
            else:
                s_r = ramp_send[r_idx]
                if s_main + s_r <= recv[j]:
                    y_main, y_ramp = s_main, s_r
                else:  # Daganzo merge: each side gets at least its priority share
                    p = merge_priority
                    y_main = float(np.median([s_main, recv[j] - s_r, p * recv[j]]))
                    y_ramp = float(np.median([s_r, recv[j] - s_main, (1 - p) * recv[j]]))
                ramp_flow[r_idx] = y_ramp
            f_total = y_main / (1 - b)
            out[i] = f_total
            exits[i] = b * f_total
            inflow[j] += y_main + y_ramp
        out[n - 1] = send[n - 1]  # free outflow at the downstream end

        # record the state the flows were computed from, then advance
        rec["t"].append(t)
        rec["k"].append(k.copy())
        rec["out"].append(out)
        rec["exit"].append(exits)
        rec["queue"].append(queue.copy())
        rec["rflow"].append(ramp_flow)
        rec["meter"].append(meter.copy())
        rec["origin"].append(origin)
        rec["lanes"].append(lanes)
        rec["limit"].append(limit.copy())

        k = np.maximum(k + h / L * (inflow - out), 0.0)
        queue = np.maximum(queue + h * (d_ramp - ramp_flow), 0.0)
        origin = max(origin + h * (d_main - y0), 0.0)
        entered += h * (d_main + d_ramp.sum())
        left += h * (out[n - 1] + exits.sum())
        t += dt_s

    result = Result(
        corridor=corridor,
        dt_s=dt_s,
        t_s=np.array(rec["t"]),
        density=np.array(rec["k"]),
        outflow=np.array(rec["out"]),
        exit_flow=np.array(rec["exit"]),
        ramp_queue=np.array(rec["queue"]).reshape(len(rec["t"]), -1),
        ramp_flow=np.array(rec["rflow"]).reshape(len(rec["t"]), -1),
        meter_rate=np.array(rec["meter"]).reshape(len(rec["t"]), -1),
        origin_queue=np.array(rec["origin"]),
        lanes_open=np.array(rec["lanes"]),
        speed_limit=np.array(rec["limit"]),
        entered=entered,
        left=left,
        final_vehicles=float(k.sum() * L + queue.sum() + origin),
    )
    result.metrics = summarise(result)
    return result


def summarise(r: Result) -> dict:
    h = r.dt_s / 3600.0
    L = r.corridor.cell_km
    main = float(r.density.sum() * L * h)
    ramps = float(r.ramp_queue.sum() * h)
    origin = float(r.origin_queue.sum() * h)
    ramp_served = r.ramp_flow.sum(axis=0) * h
    ramp_wait = r.ramp_queue.sum(axis=0) * h
    with np.errstate(divide="ignore", invalid="ignore"):
        wait_per_vehicle_min = np.where(ramp_served > 0, 60 * ramp_wait / ramp_served, 0.0)
    return {
        "total_time_spent_veh_h": main + ramps + origin,
        "mainline_veh_h": main,
        "ramp_queue_veh_h": ramps,
        "origin_queue_veh_h": origin,
        "vehicles_entered": r.entered,
        "vehicles_left": r.left,
        "vehicles_still_in_system": r.final_vehicles,
        "duration_min": float((r.t_s[-1] + r.dt_s) / 60) if len(r.t_s) else 0.0,
        "max_ramp_queue_veh": r.ramp_queue.max(axis=0).tolist() if r.ramp_queue.size else [],
        "mean_ramp_wait_min": wait_per_vehicle_min.tolist(),
        "congested_cell_minutes": float(
            (r.speed < 0.5 * r.corridor.free_speed).sum() * r.dt_s / 60
        ),
    }
