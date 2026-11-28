"""E1: how much can ramp metering save on a motorway peak, with and without an incident?

Scenario (fixed before the first run, typical literature parameters):

* 12 km, 24 cells of 0.5 km; 3 lanes, narrowing to 2 lanes at km 10
  (recurrent bottleneck, 4,000 veh/h).
* Free speed 100 km/h, 2,000 veh/h/lane, jam density 150 veh/km/lane.
* Off-ramps at km 2, 5, 8 (12% of traffic leaves at each); on-ramps at
  km 3, 6, 9 (1,800 veh/h, storage for 120 vehicles).
* Demand: 4 hours. Mainline 3,000 veh/h rising to 3,900 for 90 minutes;
  each ramp 500 rising to 700 veh/h.
* Incident case: same demand; two of three lanes blocked at km 4.5 from
  minute 45 to 75.

Controllers: no control, and ALINEA on every ramp (queue override on; the
ramp nearest the lane drop measures the bottleneck cell). The capacity drop
is uncertain in reality, so the comparison is repeated for drops of
0-20%. Headroom also depends on how close demand is to capacity, so the whole
demand profile is scaled from 70% to 115% (at 100% the peak load reaching
the lane drop is about 4,500 veh/h against 4,000 veh/h of capacity).

Delay = time spent in the corridor, on ramps and waiting to enter, minus the
time the same trips take at free speed.

Run from lab/:  python -m experiments.e1_metering
Writes results/e1/ (JSON, figures and an animated playback page).
"""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from ripple_lab.control import Alinea
from ripple_lab.corridor import Corridor, Demand, Incident, OffRamp, OnRamp, Profile, simulate
from ripple_lab.playback import write_playback
from ripple_lab.provenance import code_version

OUT = Path(__file__).resolve().parents[1] / "results" / "e1"
CAPACITY_DROPS = [0.0, 0.05, 0.10, 0.15, 0.20]
DEMAND_SCALES = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15]
MAIN_DROP = 0.10

CORRIDOR = Corridor(
    lanes=(3,) * 20 + (2,) * 4,
    capacity_drop=MAIN_DROP,
    on_ramps=(OnRamp(6), OnRamp(12), OnRamp(18)),
    off_ramps=(OffRamp(4, 0.12), OffRamp(10, 0.12), OffRamp(16, 0.12)),
)
_T = (0.0, 30.0, 60.0, 150.0, 180.0, 240.0)
DEMAND = Demand(
    mainline=Profile(_T, (3000, 3000, 3900, 3900, 3000, 3000)),
    ramps=tuple(Profile(_T, (500, 500, 700, 700, 500, 500)) for _ in range(3)),
)
INCIDENT = Incident(cell=9, start_s=45 * 60, end_s=75 * 60, lanes_open=1)
SCENARIOS = {"normal": (), "incident": (INCIDENT,)}


def scaled(demand: Demand, f: float) -> Demand:
    sc = lambda p: Profile(p.minutes, tuple(f * v for v in p.veh_h))
    return Demand(sc(demand.mainline), tuple(sc(p) for p in demand.ramps))


def peak_bottleneck_load(demand: Demand) -> float:
    """Peak veh/h reaching the lane drop if nothing queues upstream."""
    lane_drop = CORRIDOR.lanes.index(min(CORRIDOR.lanes))
    split = {r.cell: r.split for r in CORRIDOR.off_ramps}
    joins = {r.cell: max(p.veh_h) for r, p in zip(CORRIDOR.on_ramps, demand.ramps)}
    load = max(demand.mainline.veh_h)
    for cell in range(lane_drop):  # walk downstream: exits leave a cell, ramps join it
        load += joins.get(cell, 0.0)
        load *= 1 - split.get(cell, 0.0)
    return load


def make_alinea() -> Alinea:
    return Alinea(measure_cells={18: 20})


def free_flow_time(corridor: Corridor, demand: Demand = DEMAND) -> float:
    """Time the same trips take with unlimited capacity (vehicle-hours)."""
    wide = replace(corridor, lanes=tuple(10 * l for l in corridor.lanes))
    wide = replace(wide, on_ramps=tuple(replace(r, capacity=1e6) for r in corridor.on_ramps))
    return simulate(wide, demand).metrics["total_time_spent_veh_h"]


def run(corridor: Corridor, scenario: str, controlled: bool, demand: Demand = DEMAND):
    return simulate(corridor, demand, make_alinea() if controlled else None, SCENARIOS[scenario])


def delay_record(r, ff: float) -> dict:
    m = r.metrics
    return {
        **m,
        "delay_veh_h": m["total_time_spent_veh_h"] - ff,
        "delay_mainline_veh_h": m["mainline_veh_h"] - ff,
    }


def time_space(results: dict, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), dpi=150, sharex=True, sharey=True)
    km = np.arange(CORRIDOR.n_cells + 1) * CORRIDOR.cell_km
    for row, scenario in enumerate(SCENARIOS):
        for col, ctrl in enumerate(("none", "alinea")):
            ax = axes[row, col]
            r = results[scenario][ctrl]
            minutes = np.append(r.t_s, r.t_s[-1] + r.dt_s) / 60
            mesh = ax.pcolormesh(minutes, km, r.speed.T, cmap="RdYlGn", vmin=0, vmax=100,
                                 shading="flat", rasterized=True)
            for ramp in CORRIDOR.on_ramps:
                ax.axhline(ramp.cell * CORRIDOR.cell_km, color="k", lw=0.5, ls="--", alpha=0.5)
            ax.axhline(20 * CORRIDOR.cell_km, color="k", lw=1.0, alpha=0.7)
            if scenario == "incident":
                ax.add_patch(Rectangle((INCIDENT.start_s / 60, INCIDENT.cell * CORRIDOR.cell_km),
                                       (INCIDENT.end_s - INCIDENT.start_s) / 60, CORRIDOR.cell_km,
                                       fill=False, ec="k", lw=1.2))
            d = results[scenario]["records"][ctrl]["delay_veh_h"]
            title = "No control" if ctrl == "none" else "ALINEA metering"
            ax.set_title(f"{scenario.capitalize()} peak - {title}  (delay {d:,.0f} veh-h)", fontsize=9)
            ax.set_xlim(0, 300)
    for ax in axes[:, 0]:
        ax.set_ylabel("position (km, traffic flows up)")
    for ax in axes[1]:
        ax.set_xlabel("time (minutes)")
    fig.colorbar(mesh, ax=axes, label="speed (km/h)", shrink=0.8)
    fig.suptitle("E1: speed along the corridor over time. Dashed: on-ramps; solid: lane drop; box: incident",
                 fontsize=10)
    fig.savefig(path)
    plt.close(fig)


def delay_bars(results: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    labels, main, ramp, origin = [], [], [], []
    for scenario in SCENARIOS:
        for ctrl in ("none", "alinea"):
            rec = results[scenario]["records"][ctrl]
            labels.append(f"{scenario}\n{'no control' if ctrl == 'none' else 'ALINEA'}")
            main.append(rec["delay_mainline_veh_h"])
            ramp.append(rec["ramp_queue_veh_h"])
            origin.append(rec["origin_queue_veh_h"])
    x = np.arange(len(labels))
    ax.bar(x, main, label="on the motorway", color="#4c72b0")
    ax.bar(x, ramp, bottom=main, label="queued on on-ramps", color="#dd8452")
    ax.bar(x, origin, bottom=np.add(main, ramp), label="waiting to enter at the start", color="#8c8c8c")
    for i in range(len(labels)):
        ax.text(x[i], main[i] + ramp[i] + origin[i], f"{main[i] + ramp[i] + origin[i]:,.0f}",
                ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylabel("delay (vehicle-hours)")
    ax.set_title("E1: where the delay is borne (10% capacity drop)")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def drop_sensitivity(sensitivity: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    colours = {"normal": "#4c72b0", "incident": "#c44e52"}
    for scenario in ("normal", "incident"):
        rows = [s for s in sensitivity if s["scenario"] == scenario]
        x = [100 * s["capacity_drop"] for s in rows]
        ax.plot(x, [s["delay_no_control_veh_h"] for s in rows], marker="o",
                color=colours[scenario], label=f"{scenario} peak, no control")
        ax.plot(x, [s["delay_alinea_veh_h"] for s in rows], marker="s", ls="--",
                color=colours[scenario], label=f"{scenario} peak, ALINEA")
        ceiling = min(rows[0]["delay_no_control_veh_h"], rows[0]["delay_alinea_veh_h"])
        ax.axhline(ceiling, color=colours[scenario], lw=0.8, ls=":")
        ax.text(20.3, ceiling, "if breakdown\ncost nothing", color=colours[scenario],
                fontsize=8, va="center")
    ax.set_xlim(-1, 25)
    ax.set_xlabel("capacity drop (% of capacity lost once a queue forms)")
    ax.set_ylabel("delay (vehicle-hours)")
    ax.set_title("E1: breakdown is expensive; local ramp metering recovers little of it")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def demand_sweep_plot(sweep: list[dict], path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), dpi=150)
    for scenario, marker in (("normal", "o"), ("incident", "s")):
        rows = [s for s in sweep if s["scenario"] == scenario]
        x = [100 * s["peak_load_over_capacity"] for s in rows]
        ax1.plot(x, [s["delay_saved_pct"] for s in rows], marker=marker, label=f"{scenario} peak")
        ax2.plot(x, [s["delay_saved_veh_h"] for s in rows], marker=marker, label=f"{scenario} peak")
    for ax in (ax1, ax2):
        ax.axvline(100, color="0.3", lw=0.8, ls="--")
        ax.axhline(0, color="0.3", lw=0.8)
        ax.set_xlabel("peak demand at the bottleneck (% of its capacity)")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=9)
    ax1.set_ylabel("delay saved by ALINEA (%)")
    ax2.set_ylabel("delay saved by ALINEA (vehicle-hours)")
    fig.suptitle("E1: metering's headroom depends on how close demand is to capacity (10% capacity drop)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ff = free_flow_time(CORRIDOR)

    results: dict = {}
    for scenario in SCENARIOS:
        results[scenario] = {"records": {}}
        for ctrl in ("none", "alinea"):
            r = run(CORRIDOR, scenario, ctrl == "alinea")
            results[scenario][ctrl] = r
            results[scenario]["records"][ctrl] = delay_record(r, ff)

    sensitivity = []
    for drop in CAPACITY_DROPS:
        c = replace(CORRIDOR, capacity_drop=drop)
        for scenario in SCENARIOS:
            none = delay_record(run(c, scenario, False), ff)["delay_veh_h"]
            ctrl = delay_record(run(c, scenario, True), ff)["delay_veh_h"]
            sensitivity.append({
                "capacity_drop": drop, "scenario": scenario,
                "delay_no_control_veh_h": none, "delay_alinea_veh_h": ctrl,
                "delay_saved_pct": 100 * (none - ctrl) / none if none > 0 else 0.0,
            })

    demand_sweep = []
    for f in DEMAND_SCALES:
        d = scaled(DEMAND, f)
        ff_f = free_flow_time(CORRIDOR, d)
        for scenario in SCENARIOS:
            none = run(CORRIDOR, scenario, False, d).metrics["total_time_spent_veh_h"] - ff_f
            ctrl = run(CORRIDOR, scenario, True, d).metrics["total_time_spent_veh_h"] - ff_f
            demand_sweep.append({
                "demand_scale": f, "scenario": scenario,
                "peak_load_over_capacity": peak_bottleneck_load(d) / (2 * CORRIDOR.lane_capacity),
                "delay_no_control_veh_h": none, "delay_alinea_veh_h": ctrl,
                "delay_saved_veh_h": none - ctrl,
                "delay_saved_pct": 100 * (none - ctrl) / none if none > 1e-6 else 0.0,
            })

    corridor_spec = asdict(CORRIDOR)
    (OUT / "e1_metering.json").write_text(json.dumps({
        "experiment": "E1",
        "question": "How much delay can ramp metering save on a motorway peak, with and without an incident?",
        "corridor": corridor_spec,
        "demand": {"minutes": list(_T), "mainline_veh_h": list(DEMAND.mainline.veh_h),
                   "ramp_veh_h": list(DEMAND.ramps[0].veh_h)},
        "incident": asdict(INCIDENT),
        "controller": {k: v for k, v in asdict(make_alinea()).items() if not k.startswith("_")},
        "free_flow_time_veh_h": ff,
        "results": {s: results[s]["records"] for s in SCENARIOS},
        "capacity_drop_sensitivity": sensitivity,
        "demand_sweep": demand_sweep,
        "code_version": code_version(),
    }, indent=2) + "\n", newline="\n")

    time_space(results, OUT / "fig_e1_time_space.png")
    delay_bars(results, OUT / "fig_e1_delay_breakdown.png")
    drop_sensitivity(sensitivity, OUT / "fig_e1_capacity_drop.png")
    demand_sweep_plot(demand_sweep, OUT / "fig_e1_demand_sweep.png")
    write_playback(
        OUT / "e1_playback.html",
        title="E1 playback: ramp metering on a motorway peak",
        corridor=CORRIDOR,
        runs={s: {"No control": results[s]["none"], "ALINEA metering": results[s]["alinea"]}
              for s in SCENARIOS},
        scenario_labels={"normal": "Normal peak", "incident": "Peak with incident (km 4.5, min 45-75)"},
        incidents={"incident": [INCIDENT]},
        free_flow_veh_h=ff,
    )

    for s in SCENARIOS:
        a, b = results[s]["records"]["none"], results[s]["records"]["alinea"]
        saved = 100 * (a["delay_veh_h"] - b["delay_veh_h"]) / a["delay_veh_h"]
        print(f"{s:>9}: delay {a['delay_veh_h']:,.0f} -> {b['delay_veh_h']:,.0f} veh-h "
              f"({saved:+.1f}% saved); ramp queue share {b['ramp_queue_veh_h']:,.0f} veh-h; "
              f"max ramp queue {max(b['max_ramp_queue_veh']):.0f}")
    for row in sensitivity:
        print(f"drop {row['capacity_drop']:.2f} {row['scenario']:>9}: saved {row['delay_saved_pct']:+.1f}%")
    for row in demand_sweep:
        print(f"demand x{row['demand_scale']:.2f} (peak {100 * row['peak_load_over_capacity']:.0f}% of cap) "
              f"{row['scenario']:>9}: {row['delay_no_control_veh_h']:,.0f} -> {row['delay_alinea_veh_h']:,.0f} "
              f"veh-h ({row['delay_saved_pct']:+.1f}%)")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
