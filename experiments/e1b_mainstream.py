"""E1b: can speed-limit (mainstream) control capture the breakdown headroom E1 found?

Builds on E1's corridor, demand and incident unchanged (imported from
e1_metering). The methods are borrowed from the literature summarised in
docs/literature-e1b.md:

* Lower bound: the relaxed, no-capacity-drop cell transmission LP (Gomes and
  Horowitz's relaxation). No controller in our engine can beat it.
* Mainstream control: variable speed limits in an application area upstream of
  each bottleneck with an acceleration area before it (Carlson et al., 2011),
  using our incremental PI law on bottleneck criticality.
  Loop A guards the lane drop at km 10 (limits on km 7-9). Loop B guards the
  incident site at km 4.5 (limits on km 2.5-4); it stays idle when there is no
  incident.

Controllers compared: none; ALINEA (E1); speed limits; speed limits + ALINEA;
and speed limits + ALINEA with idealised limits (any speed down to 5 km/h in
1 km/h steps instead of 20 km/h in 10 km/h steps), to separate the cost of
practical restrictions from the limits of the control law. The speed-limit
gain is not published in the sources we could read, so it is swept and every
value is reported.

Run from lab/:  python -m experiments.e1b_mainstream
Writes results/e1b/ (JSON, figures and an animated playback page).
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from experiments.e1_metering import (
    CORRIDOR, DEMAND, INCIDENT, SCENARIOS, free_flow_time, make_alinea,
)
from ripple_lab.control import MainstreamControl, SpeedLimitLoop
from ripple_lab.corridor import simulate
from ripple_lab.lp_bound import lower_bound
from ripple_lab.playback import write_playback
from ripple_lab.provenance import code_version

OUT = Path(__file__).resolve().parents[1] / "results" / "e1b"
LOOPS = (
    SpeedLimitLoop(area=(14, 15, 16, 17), measure=(19, 20)),  # lane drop at km 10
    SpeedLimitLoop(area=(5, 6, 7), measure=(8, 9)),  # incident site at km 4.5
)
GAINS = [0.05, 0.1, 0.2, 0.4]
MAIN_GAIN = 0.2
CONTROLLERS = ("none", "alinea", "speed", "speed+alinea", "ideal+alinea")
LABELS = {"none": "No control", "alinea": "ALINEA ramp metering",
          "speed": "Speed limits", "speed+alinea": "Speed limits + ALINEA",
          "ideal+alinea": "Idealised limits + ALINEA"}
IDEAL = {"min_speed": 5.0, "step": 1.0}


def run(scenario: str, ctrl: str, gain: float = MAIN_GAIN):
    meter = make_alinea() if "alinea" in ctrl else None
    if "ideal" in ctrl:
        speed = MainstreamControl(LOOPS, k_i=gain, **IDEAL)
    elif "speed" in ctrl:
        speed = MainstreamControl(LOOPS, k_i=gain)
    else:
        speed = None
    return simulate(CORRIDOR, DEMAND, meter, SCENARIOS[scenario], speed_control=speed)


def delay_chart(records: dict, bounds: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150, sharey=True)
    colours = ["#8c8c8c", "#dd8452", "#4c72b0", "#55a868", "#8172b3"]
    for ax, scenario in zip(axes, SCENARIOS):
        vals = [records[scenario][c]["delay_veh_h"] for c in CONTROLLERS]
        bars = ax.bar(range(len(vals)), vals, color=colours)
        for b, val in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, val, f"{val:,.0f}", ha="center", va="bottom", fontsize=8)
        for key, style, label in (("lp_storage", "--", "best possible, ramp storage respected"),
                                  ("lp_free", ":", "best possible, unlimited ramp storage")):
            ax.axhline(bounds[scenario][key]["delay_veh_h"], color="k", ls=style, lw=1, label=label)
        ax.set_xticks(range(len(vals)), [LABELS[c].replace(" + ", "\n+ ").replace(" ramp", "\nramp")
                                         .replace("Idealised limits", "Idealised\nlimits")
                                         for c in CONTROLLERS], fontsize=7)
        ax.set_title(f"{scenario.capitalize()} peak", fontsize=10)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("delay (vehicle-hours)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("E1b: speed-limit control against the optimal-control bound (10% capacity drop)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def time_space(runs: dict, bounds_full: dict, records: dict, bounds: dict, path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), dpi=150, sharex=True, sharey=True)
    km = np.arange(CORRIDOR.n_cells + 1) * CORRIDOR.cell_km
    for row, scenario in enumerate(SCENARIOS):
        panels = [("No control", runs[scenario]["none"], records[scenario]["none"]["delay_veh_h"]),
                  ("Speed limits + ALINEA", runs[scenario]["speed+alinea"],
                   records[scenario]["speed+alinea"]["delay_veh_h"]),
                  ("Optimal plan (LP bound)", bounds_full[scenario], bounds[scenario]["lp_storage"]["delay_veh_h"])]
        for col, (title, r, delay) in enumerate(panels):
            ax = axes[row, col]
            speed = np.minimum(np.nan_to_num(r.speed, posinf=100.0), 100.0)
            minutes = np.append(r.t_s, r.t_s[-1] + r.dt_s) / 60
            mesh = ax.pcolormesh(minutes, km, speed.T, cmap="RdYlGn", vmin=0, vmax=100,
                                 shading="flat", rasterized=True)
            limited = getattr(r, "speed_limit", None)
            if limited is not None:
                on = (limited < 100).any(axis=0)
                for cell in np.flatnonzero(on):
                    ax.axhline((cell + 0.5) * CORRIDOR.cell_km, color="k", lw=0.4, ls=":", alpha=0.6)
            ax.axhline(10, color="k", lw=1.0, alpha=0.7)
            if scenario == "incident":
                ax.add_patch(Rectangle((INCIDENT.start_s / 60, INCIDENT.cell * CORRIDOR.cell_km),
                                       (INCIDENT.end_s - INCIDENT.start_s) / 60, CORRIDOR.cell_km,
                                       fill=False, ec="k", lw=1.2))
            ax.set_title(f"{scenario.capitalize()}: {title}\n(delay {delay:,.0f} veh-h)", fontsize=9)
            ax.set_xlim(0, 300)
    for ax in axes[:, 0]:
        ax.set_ylabel("position (km)")
    for ax in axes[1]:
        ax.set_xlabel("time (minutes)")
    fig.colorbar(mesh, ax=axes, label="speed (km/h)", shrink=0.8)
    fig.suptitle("E1b: speed over time and distance. Dotted: speed-limited cells; solid: lane drop; box: incident",
                 fontsize=10)
    fig.savefig(path)
    plt.close(fig)


def gain_chart(gain_rows: list[dict], bounds: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    colours = {"normal": "#4c72b0", "incident": "#c44e52"}
    for scenario in ("normal", "incident"):
        for ctrl, style in (("speed+alinea", "-"), ("ideal+alinea", "--")):
            rows = [g for g in gain_rows if g["scenario"] == scenario and g["controller"] == ctrl]
            ax.plot([g["gain"] for g in rows], [g["delay_veh_h"] for g in rows], marker="o", ls=style,
                    color=colours[scenario], label=f"{scenario}: {LABELS[ctrl]}")
        ax.axhline(bounds[scenario]["lp_storage"]["delay_veh_h"], ls=":", lw=1, color=colours[scenario])
    ax.set_xscale("log", base=2)
    ax.set_xlabel("controller gain (speed factor per unit criticality error per minute)")
    ax.set_ylabel("delay (vehicle-hours)")
    ax.set_title("E1b: sensitivity to the speed-limit gain (dotted: LP bound)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ff = free_flow_time(CORRIDOR)
    runs, records, bounds, bounds_full = {}, {}, {}, {}
    for scenario in SCENARIOS:
        runs[scenario], records[scenario], bounds[scenario] = {}, {}, {}
        for ctrl in CONTROLLERS:
            r = run(scenario, ctrl)
            runs[scenario][ctrl] = r
            m = r.metrics
            records[scenario][ctrl] = {**m, "delay_veh_h": m["total_time_spent_veh_h"] - ff}
        for key, storage in (("lp_free", False), ("lp_storage", True)):
            b = lower_bound(CORRIDOR, DEMAND, SCENARIOS[scenario], ramp_storage=storage)
            bounds[scenario][key] = {
                "total_time_spent_veh_h": b.total_time_spent_veh_h,
                "delay_veh_h": b.total_time_spent_veh_h - ff,
                "vehicles_at_horizon": b.vehicles_at_horizon,
                "ramp_queue_veh_h": float(b.ramp_queue.sum() * b.dt_s / 3600),
                "status": b.status,
            }
            if storage:
                bounds_full[scenario] = b

    gain_rows = []
    for gain in GAINS:
        for scenario in SCENARIOS:
            for ctrl in ("speed+alinea", "ideal+alinea"):
                r = run(scenario, ctrl, gain)
                gain_rows.append({"gain": gain, "scenario": scenario, "controller": ctrl,
                                  "delay_veh_h": r.metrics["total_time_spent_veh_h"] - ff})

    (OUT / "e1b_mainstream.json").write_text(json.dumps({
        "experiment": "E1b",
        "question": "Can speed-limit (mainstream) control capture the breakdown headroom E1 found?",
        "builds_on": "experiments/e1_metering.py (corridor, demand, incident unchanged)",
        "literature": "docs/literature-e1b.md",
        "speed_limit_loops": [asdict(l) for l in LOOPS],
        "speed_controller": {k: v for k, v in asdict(MainstreamControl(LOOPS, k_i=MAIN_GAIN)).items()
                             if not k.startswith("_") and k != "loops"},
        "free_flow_time_veh_h": ff,
        "results": records,
        "bounds": bounds,
        "gain_sensitivity": gain_rows,
        "code_version": code_version(),
    }, indent=2) + "\n", newline="\n")

    delay_chart(records, bounds, OUT / "fig_e1b_delay.png")
    time_space(runs, bounds_full, records, bounds, OUT / "fig_e1b_time_space.png")
    gain_chart(gain_rows, bounds, OUT / "fig_e1b_gain.png")
    write_playback(
        OUT / "e1b_playback.html",
        title="E1b playback: speed-limit control on a motorway peak",
        corridor=CORRIDOR,
        runs={s: {LABELS[c]: runs[s][c] for c in ("none", "speed+alinea", "ideal+alinea")} for s in SCENARIOS},
        scenario_labels={"normal": "Normal peak", "incident": "Peak with incident (km 4.5, min 45-75)"},
        incidents={"incident": [INCIDENT]},
        free_flow_veh_h=ff,
    )

    for s in SCENARIOS:
        b = bounds[s]
        line = ", ".join(f"{LABELS[c]} {records[s][c]['delay_veh_h']:,.0f}" for c in CONTROLLERS)
        print(f"{s:>9}: {line}; bound {b['lp_storage']['delay_veh_h']:,.0f} "
              f"(storage) / {b['lp_free']['delay_veh_h']:,.0f} (free); "
              f"left at horizon {b['lp_storage']['vehicles_at_horizon']:.3f}")
    for g in gain_rows:
        print(f"gain {g['gain']:<5} {g['scenario']:>9} {g['controller']:>13}: {g['delay_veh_h']:,.0f}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
