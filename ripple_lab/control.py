"""Ramp-metering controllers for the corridor model.

ALINEA (Papageorgiou, Hadj-Salem & Blosseville, 1991) is a local integral
feedback law: raise the ramp's release rate when the mainline just downstream
of the merge is below a target density, lower it when above. Here it acts on
lane density rather than detector occupancy (about 1.8 veh/km/lane per
percentage point of occupancy for 5.5 m effective vehicle length, so the
classic gain of 70 veh/h per % is roughly 40 veh/h per veh/km/lane).

A queue override (Smaragdis & Papageorgiou, 2003) releases enough vehicles to
keep the ramp queue within its storage, so metering cannot push queues onto
surface streets that the model does not represent.

Breakdown guard: in a first-order model, once a merge breaks down the queue
sits upstream of it and the cell downstream flows freely at the dropped rate,
so a downstream-only measurement reads "below target" and never meters. Real
detectors in the merge area see the congestion. With ``breakdown_guard`` the
controller also reads the mainline cell just upstream of the merge and uses
the larger of the two lane densities.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .corridor import Corridor, State


@dataclass
class Alinea:
    gain: float = 40.0  # veh/h per veh/km/lane
    target_fraction: float = 0.95  # target as a share of critical lane density
    min_rate: float = 200.0
    control_period_s: float = 60.0
    queue_override: bool = True
    breakdown_guard: bool = True
    # ramp cell -> cell to measure instead of the one just downstream of the
    # merge, e.g. a lane-drop bottleneck a little further on (as in PI-ALINEA)
    measure_cells: dict[int, int] = field(default_factory=dict)
    _rates: np.ndarray | None = field(default=None, repr=False)

    def rates(self, state: State, corridor: Corridor) -> np.ndarray:
        caps = np.array([r.capacity for r in corridor.on_ramps], dtype=float)
        if self._rates is None:
            self._rates = caps.copy()
        target = self.target_fraction * corridor.critical_lane_density
        n = corridor.n_cells
        new = np.empty_like(caps)
        for j, ramp in enumerate(corridor.on_ramps):
            cell = self.measure_cells.get(ramp.cell, min(ramp.cell + 1, n - 1))
            measured = state.lane_density[cell]
            if self.breakdown_guard:
                measured = max(measured, state.lane_density[ramp.cell - 1])
            r = self._rates[j] + self.gain * (target - measured)
            r = float(np.clip(r, self.min_rate, ramp.capacity))
            if self.queue_override:
                needed = (state.ramp_queue[j] - ramp.max_queue) / (self.control_period_s / 3600)
                needed += state.ramp_demand[j]
                r = max(r, min(needed, ramp.capacity))
            new[j] = r
        self._rates = new
        return new


@dataclass(frozen=True)
class SpeedLimitLoop:
    """One mainstream-control loop: limit ``area``, measure ``measure`` cells.

    Leave at least one cell between the area and the bottleneck as an
    acceleration area (Carlson et al., 2011).
    """

    area: tuple[int, ...]
    measure: tuple[int, ...]


@dataclass
class MainstreamControl:
    """Mainstream traffic flow control with variable speed limits.

    Structure after Carlson, Papamichail and Papageorgiou (2011): a speed-limit
    application area upstream of the bottleneck and feedback on the
    bottleneck's state. The law here is our own incremental PI on
    *criticality* (density over the current critical density, so a lane-closing
    incident is measured correctly), using the largest criticality among the
    ``measure`` cells, which plays the same role as ALINEA's breakdown guard.
    Limits move in ``step`` km/h increments between ``min_speed`` and the free
    speed. See docs/literature-e1b.md.
    """

    loops: tuple[SpeedLimitLoop, ...]
    target: float = 0.95
    k_i: float = 0.2  # change in speed factor per unit criticality error per period
    k_p: float = 0.0
    min_speed: float = 20.0
    step: float = 10.0
    _factor: list[float] | None = field(default=None, repr=False)
    _previous: list[float] | None = field(default=None, repr=False)

    def limits(self, state: State, corridor: Corridor) -> np.ndarray:
        v = corridor.free_speed
        if self._factor is None:
            self._factor = [1.0] * len(self.loops)
            self._previous = [self.target] * len(self.loops)
        out = np.full(corridor.n_cells, v)
        for idx, loop in enumerate(self.loops):
            c = float(max(state.criticality[list(loop.measure)]))
            b = (self._factor[idx] + self.k_p * (self._previous[idx] - c)
                 + self.k_i * (self.target - c))
            b = float(np.clip(b, self.min_speed / v, 1.0))
            self._factor[idx], self._previous[idx] = b, c
            limit = max(self.min_speed, self.step * round(b * v / self.step))
            for cell in loop.area:
                out[cell] = min(out[cell], limit)
        return out
