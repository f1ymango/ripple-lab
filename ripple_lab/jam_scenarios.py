"""Moving-jam test scenarios built in code (docs/moving-jams-plan.md, section 4).

Single-class chains with E1's freeway class (100 km/h, 2,000 veh/h/lane,
150 veh/km/lane, capacity drop 10%), so the queue discharge state is
q_D = 1,800 veh/h/lane at k_D = 18 veh/km/lane and the congested wave speed
from it is w_D = q_D / (k_J - k_D) = 13.64 km/h.
"""

from __future__ import annotations

from .scenario import UNITS, from_dict

SPEED, CAP, JAM, DROP = 100.0, 2000.0, 150.0, 0.1


def _link(lid, a, b, length, lanes=3):
    return {"link_id": lid, "from_node_id": a, "to_node_id": b, "directed": True, "facility_type": "freeway",
            "length": length, "lanes": lanes, "free_speed": SPEED, "capacity": CAP, "rpl_jam_density": JAM}


def lane_drop_chain(inflow: float = 4500.0, upstream_km: float = 5.0, downstream_km: float = 2.0,
                    minutes: float = 60.0, cell_km: float = 0.5, capacity_drop: float = DROP) -> dict:
    """A three-lane link A into a two-lane link B (an E1-like lane drop, the
    setup of M2), with a constant inflow of ``inflow`` veh/h for ``minutes``."""
    return from_dict({
        "ripple_scenario": "0.2", "name": "lane-drop chain", "config": dict(UNITS),
        "node": [{"node_id": "O"}, {"node_id": "LD"}, {"node_id": "D"}],
        "link": [_link("A", "O", "LD", upstream_km, 3), _link("B", "LD", "D", downstream_km, 2)],
        "demand": [{"origin_node_id": "O", "destination_node_id": "D",
                    "profile": {"minutes": [0.0, minutes], "veh_h": [inflow, inflow]}}],
        "behaviour": {"model": "fixed_splits", "splits": []},
        "physics": {"cell_length": cell_km, "capacity_drop": capacity_drop},
    })


def merge_chain(main_lane: float = 1800.0, ramp: float = 1000.0, ramp_end_min: float = 20.0,
                minutes: float = 60.0, upstream_km: float = 6.0, downstream_km: float = 2.0,
                cell_km: float = 0.5, capacity_drop: float = DROP) -> dict:
    """A three-lane link A and an on-ramp R merging into a three-lane link B
    (the setup of M10, after van der Gun et al., 2017, section 7.1). The
    mainline carries ``main_lane`` veh/h per lane for ``minutes``, the ramp
    ``ramp`` veh/h until ``ramp_end_min``: together above B's capacity, so a
    queue stands on A while the ramp is busy."""
    ramp_link = {"link_id": "R", "from_node_id": "OR", "to_node_id": "J", "directed": True,
                 "facility_type": "on_ramp", "length": 0.3, "lanes": 1, "free_speed": 60, "capacity": 1800}
    return from_dict({
        "ripple_scenario": "0.2", "name": "on-ramp merge chain", "config": dict(UNITS),
        "node": [{"node_id": "O"}, {"node_id": "OR"}, {"node_id": "J"}, {"node_id": "D"}],
        "link": [_link("A", "O", "J", upstream_km, 3), ramp_link, _link("B", "J", "D", downstream_km, 3)],
        "demand": [{"origin_node_id": "O", "destination_node_id": "D",
                    "profile": {"minutes": [0.0, minutes], "veh_h": [3 * main_lane] * 2}},
                   {"origin_node_id": "OR", "destination_node_id": "D",
                    "profile": {"minutes": [0.0, ramp_end_min], "veh_h": [ramp, ramp]}}],
        "behaviour": {"model": "fixed_splits", "splits": []},
        "levers": [{"lever_id": "meter", "type": "ramp_meter", "link_id": "R"}],
        "physics": {"cell_length": cell_km, "capacity_drop": capacity_drop, "merge_priority": 0.75},
    })


def closure_chain(inflow_lane: float = 1800.0, length_km: float = 10.0, cell_km: float = 0.5, lanes: int = 3,
                  close_min: tuple[float, float] = (10.0, 15.0), minutes: float = 60.0,
                  capacity_drop: float = DROP) -> dict:
    """One ``lanes``-lane freeway link A from O to D, ``length_km`` long, with
    the last piece fully closed (``lanes_open`` 0) over ``close_min`` and a
    constant inflow of ``inflow_lane`` veh/h per lane for ``minutes``
    (the setup of M3-M7)."""
    end_m = 1000.0 * length_km
    return from_dict({
        "ripple_scenario": "0.2", "name": "moving-jam chain with a temporary full closure", "config": dict(UNITS),
        "node": [{"node_id": "O"}, {"node_id": "D"}],
        "link": [_link("A", "O", "D", length_km, lanes)],
        "demand": [{"origin_node_id": "O", "destination_node_id": "D",
                    "profile": {"minutes": [0.0, minutes], "veh_h": [inflow_lane * lanes] * 2}}],
        "behaviour": {"model": "fixed_splits", "splits": []},
        "events": [{"event_id": "full_closure", "type": "lane_closure", "link_id": "A",
                    "start_lr": end_m - 1000.0 * cell_km, "end_lr": end_m, "lanes_open": 0,
                    "start_min": close_min[0], "end_min": close_min[1]}],
        "physics": {"cell_length": cell_km, "capacity_drop": capacity_drop},
    })


# ---------------------------------------------------------------- measurements
# Shared by tests/test_moving_jams.py and experiments/moving_jams.py.
K_D, K_C, K_S, K_J = (1 - DROP) * CAP / SPEED, CAP / SPEED, 40.0, JAM  # veh/km/lane
Q_D, Q_S = (1 - DROP) * CAP, (1 - DROP) * CAP / (JAM - (1 - DROP) * CAP / SPEED) * (JAM - 40.0)  # veh/h/lane
W_D = Q_D / (K_J - K_D)  # km/h


def density(engine, run, link: str = "A"):
    """veh/km/lane per piece of ``link`` and step, and the piece centres (km)."""
    import numpy as np

    pcs = engine.pieces[link]
    rows = [engine.index[pc.name] for pc in pcs]
    lengths = np.array([pc.length_km for pc in pcs])
    return run.occupancy[rows] / lengths[:, None] / pcs[0].lanes, np.cumsum(lengths) - lengths / 2


def crossings(k, level: float, after_step: int, down: bool = True):
    """Per piece: the first time (steps, interpolated) after ``after_step`` its
    density crosses ``level`` downwards (or upwards); NaN if never."""
    import numpy as np

    out = np.full(k.shape[0], np.nan)
    for i, series in enumerate(k):
        s = series[after_step:]
        hit = (s[:-1] > level) & (s[1:] <= level) if down else (s[:-1] < level) & (s[1:] >= level)
        if hit.any():
            j = int(np.argmax(hit))
            out[i] = after_step + j + (s[j] - level) / (s[j] - s[j + 1])
    return out


def front_speed(times_steps, centres, dt: float, lo_km: float, hi_km: float) -> float:
    """Least-squares speed (km/h) of a front crossing the piece centres in [lo, hi]."""
    import numpy as np

    sel = (centres >= lo_km) & (centres <= hi_km) & ~np.isnan(times_steps)
    if sel.sum() < 5:
        raise ValueError("the front crosses fewer than 5 pieces in the range")
    return float(np.polyfit(times_steps[sel] * dt / 3600, centres[sel], 1)[0])


def head_speed(engine, run, dt: float, open_min: float = 15.0) -> float:
    """Speed (km/h) of a closure chain's jam head after the reopening: the
    times each piece's density falls through the middle of k_D and k_J, over
    km 1-9."""
    k, centres = density(engine, run)
    return front_speed(crossings(k, (K_D + K_J) / 2, int(open_min * 60 / dt)), centres, dt, 1.0, 9.0)
