"""Optimal-control lower bound on corridor delay (relaxed cell transmission LP).

Following Gomes and Horowitz's relaxation, the cell transmission model is
written with every flow *at most* its sending and receiving limits instead of
exactly their minimum, and without the capacity drop. The resulting linear
program minimises total time spent (motorway + ramp queues + origin queue)
over a fixed horizon.

Every controller in :mod:`ripple_lab.corridor` produces flows that satisfy
these constraints: the capacity drop and speed limits only shrink what can
flow, and metering only holds vehicles back. So the LP optimum is a lower
bound on the total time spent of any such controller on the same demand and
incidents (up to vehicles left in the system at the horizon, which the result
reports). The bound can hold vehicles at any cell, an idealised mainstream
control, so it may not be achievable in practice.

Off-ramps keep the fixed split, which keeps the problem linear: exits are
``split * outflow`` of the cell.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from .corridor import Corridor, Demand, Incident


@dataclass(frozen=True)
class Bound:
    status: str
    total_time_spent_veh_h: float
    vehicles_at_horizon: float
    dt_s: float
    t_s: np.ndarray
    density: np.ndarray  # (steps, cells) veh/km at the start of each step
    outflow: np.ndarray  # (steps, cells) veh/h total leaving each cell
    ramp_queue: np.ndarray  # (steps, ramps) vehicles
    origin_queue: np.ndarray  # (steps,)

    @property
    def speed(self) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.where(self.density > 1e-6, self.outflow / self.density, np.inf)
        return v


def lower_bound(
    corridor: Corridor,
    demand: Demand,
    incidents: tuple[Incident, ...] = (),
    horizon_s: float = 6 * 3600.0,
    dt_s: float = 10.0,
    ramp_storage: bool = False,
) -> Bound:
    """Solve the relaxed, no-capacity-drop LP. ``ramp_storage`` caps ramp queues."""
    h = dt_s / 3600.0
    L = corridor.cell_km
    v, w = corridor.free_speed, corridor.wave_speed
    N, T = corridor.n_cells, int(round(horizon_s / dt_s))
    R = len(corridor.on_ramps)
    lanes = np.array(corridor.lanes, float)
    kj = lanes * corridor.lane_jam_density
    split = np.zeros(N)
    off_cap = np.full(N, np.inf)
    for r in corridor.off_ramps:
        split[r.cell], off_cap[r.cell] = r.split, r.capacity
    ramp_at = {r.cell: j for j, r in enumerate(corridor.on_ramps)}

    cap = np.tile(lanes * corridor.lane_capacity, (T, 1))
    for inc in incidents:
        for t in range(T):
            if inc.start_s <= t * dt_s < inc.end_s:
                cap[t, inc.cell] = min(cap[t, inc.cell], inc.lanes_open * corridor.lane_capacity)
    d_main = np.array([demand.mainline.at(t * dt_s) for t in range(T)]) * h
    d_ramp = np.array([[p.at(t * dt_s) for p in demand.ramps] for t in range(T)]).reshape(T, R) * h

    # variable layout
    o_n = 0
    o_f = o_n + (T + 1) * N
    o_r = o_f + T * N
    o_q = o_r + T * R
    o_y = o_q + (T + 1) * R
    o_o = o_y + T
    n_var = o_o + (T + 1)
    n_ = lambda t, i: o_n + t * N + i
    f_ = lambda t, i: o_f + t * N + i
    r_ = lambda t, j: o_r + t * R + j
    q_ = lambda t, j: o_q + t * R + j
    y_ = lambda t: o_y + t
    oq = lambda t: o_o + t

    lb = np.zeros(n_var)
    ub = np.full(n_var, np.inf)
    for i in range(N):
        ub[n_(0, i)] = 0.0
    for j in range(R):
        ub[q_(0, j)] = 0.0
    ub[oq(0)] = 0.0
    for t in range(T):
        for i in range(N):
            limit = cap[t, i] * h
            if split[i] > 0:
                limit = min(limit, off_cap[i] * h / split[i])
            ub[f_(t, i)] = limit
        for j, ramp in enumerate(corridor.on_ramps):
            ub[r_(t, j)] = ramp.capacity * h
    if ramp_storage:
        for t in range(T + 1):
            for j, ramp in enumerate(corridor.on_ramps):
                ub[q_(t, j)] = min(ub[q_(t, j)], ramp.max_queue)

    eq_r, eq_c, eq_v, eq_b = [], [], [], []
    in_r, in_c, in_v, in_b = [], [], [], []
    row_eq = row_in = 0

    def eq(entries, rhs):
        nonlocal row_eq
        for c, val in entries:
            eq_r.append(row_eq); eq_c.append(c); eq_v.append(val)
        eq_b.append(rhs); row_eq += 1

    def le(entries, rhs):
        nonlocal row_in
        for c, val in entries:
            in_r.append(row_in); in_c.append(c); in_v.append(val)
        in_b.append(rhs); row_in += 1

    for t in range(T):
        for i in range(N):
            entries = [(n_(t + 1, i), 1.0), (n_(t, i), -1.0), (f_(t, i), 1.0)]
            if i > 0:
                entries.append((f_(t, i - 1), -(1 - split[i - 1])))
            else:
                entries.append((y_(t), -1.0))
            if i in ramp_at:
                entries.append((r_(t, ramp_at[i]), -1.0))
            eq(entries, 0.0)
            # sending: outflow <= v h / L * n
            le([(f_(t, i), 1.0), (n_(t, i), -v * h / L)], 0.0)
            # receiving: inflow <= capacity and <= w h (kj - n / L)
            inflow = [(y_(t), 1.0)] if i == 0 else [(f_(t, i - 1), 1 - split[i - 1])]
            if i in ramp_at:
                inflow.append((r_(t, ramp_at[i]), 1.0))
            le(inflow, cap[t, i] * h)
            le(inflow + [(n_(t, i), w * h / L)], w * h * kj[i])
        for j in range(R):
            eq([(q_(t + 1, j), 1.0), (q_(t, j), -1.0), (r_(t, j), 1.0)], d_ramp[t, j])
            le([(r_(t, j), 1.0), (q_(t, j), -1.0)], d_ramp[t, j])
        eq([(oq(t + 1), 1.0), (oq(t), -1.0), (y_(t), 1.0)], d_main[t])
        le([(y_(t), 1.0), (oq(t), -1.0)], d_main[t])

    cost = np.zeros(n_var)
    for t in range(T):
        cost[[n_(t, i) for i in range(N)]] = h
        cost[[q_(t, j) for j in range(R)]] = h
        cost[oq(t)] = h

    A_eq = coo_matrix((eq_v, (eq_r, eq_c)), shape=(row_eq, n_var)).tocsr()
    A_ub = coo_matrix((in_v, (in_r, in_c)), shape=(row_in, n_var)).tocsr()
    res = linprog(cost, A_ub=A_ub, b_ub=in_b, A_eq=A_eq, b_eq=eq_b,
                  bounds=np.column_stack([lb, ub]), method="highs")
    if res.status != 0:
        raise RuntimeError(f"LP failed: {res.message}")
    x = res.x
    n = x[o_n:o_f].reshape(T + 1, N)
    f = x[o_f:o_r].reshape(T, N)
    q = x[o_q:o_y].reshape(T + 1, R)
    o = x[o_o:]
    return Bound(
        status=res.message,
        total_time_spent_veh_h=float(res.fun),
        vehicles_at_horizon=float(n[T].sum() + q[T].sum() + o[T]),
        dt_s=dt_s,
        t_s=np.arange(T) * dt_s,
        density=n[:T] / L,
        outflow=f / h,
        ramp_queue=q[:T],
        origin_queue=o[:T],
    )
