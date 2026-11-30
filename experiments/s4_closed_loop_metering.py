"""S4: closed-loop metering with the capacity drop, under demand noise.

S3's optimised plans live just below breakdown and are fragile when run open
loop (docs/metering-with-drop-s3.md, finding 3). Literature:

* Papamichail et al. (2010): run the optimal plan through local feedback
  (ALINEA) that tracks its densities, in a hierarchy.
* Bellemans, De Schutter and De Moor (2002); Hegyi, De Schutter and
  Hellendoorn (2005); Cao, Nilsson and Coogan (2021): receding-horizon
  re-optimisation (MPC) from the current state; with a drop, MPC that models
  it is optimal for a long enough horizon (Cao et al.).
* Frejo and De Schutter (2019), FF-ALINEA: feed-forward for bottlenecks far
  from the ramp (abstract only; not implemented here).

On E1 (normal and incident peaks, 10% drop) we compare no control, ALINEA,
S3's plan open loop, the plan with tracking feedback, and MPC, on the nominal
demand and on random demand realisations (ripple_lab.closed_loop.demand_factors).
Every controller plans or is tuned on the nominal demand; the plant runs the
realised one.

Run from lab/:  python -m experiments.s4_closed_loop_metering
Writes results/s4/ (JSON, figures, playback). About 40 minutes on a laptop CPU.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.e1_metering import CORRIDOR, INCIDENT, make_alinea
from ripple_lab import scenario as spec
from ripple_lab.closed_loop import PlanSchedule, PlanTracking, RecedingHorizon, demand_factors
from ripple_lab.engine_unsim import CorridorBridge, Engine
from ripple_lab.playback import write_playback
from ripple_lab.provenance import code_version

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / "results" / "s4"
SCENARIO = LAB / "scenarios" / "e1_corridor.json"
S3_RESULTS = LAB / "results" / "s3" / "s3_metering_with_drop.json"
DT, HORIZON_S = 10.0, 6 * 3600.0
SCENARIOS = {"normal": None, "incident": "incident"}
REALISATIONS = 10
NOISE = {"level_sd": 0.05, "block_sd": 0.05, "block_s": 600.0, "phi": 0.8}
MPC = {"horizon_s": 7200.0, "every_s": 600.0, "evaluations": 640, "popsize": 16, "sigma0": 0.15,
       "plan_period_s": 600.0}
TRACK_GAIN = 40.0
# measured corridor cells per ramp cell: the cell before the merge and the one
# after it, or the lane drop for the last ramp (as ALINEA in E1)
MEASURE_CELLS = {6: (5, 7), 12: (11, 13), 18: (17, 20)}
CONTROLLERS = ("no control", "ALINEA", "plan, open loop", "plan + feedback", "MPC")
COLOURS = {"no control": "0.45", "ALINEA": "#7f3c8d", "plan, open loop": "#e0a458", "plan + feedback": "#2a7ab9",
           "MPC": "#c8641e"}


def tts(run) -> float:
    return run.metrics["total_time_spent_veh_h"]


def plan_controllers(engine: Engine, cs, plan: np.ndarray, storage: bool = False):
    """S3's plan as meter rates per minute, and the densities it predicts at
    each meter's measured cells (the tracking setpoints)."""
    fine = engine.jax("fraction", 60.0, drop=True, storage=storage)
    released = fine.released(plan)
    s = fine.counts(fine.jnp.asarray(plan))
    occ = (np.array(s.cum_arrival) - np.array(s.cum_departure))[:, : engine.tsize]
    br = CorridorBridge(engine, cs)
    per = int(round(60.0 / engine.dt))
    rates, targets, measure, caps = {}, {}, {}, {}
    lever_row = {lv: j for j, lv in enumerate(engine.meters)}
    for lv, ramp in zip(br.ramp_lever, cs.corridor.on_ramps):
        pieces = [br.cell_piece[c] for c in MEASURE_CELLS[ramp.cell]]
        dens = np.max([occ[engine.index[p]] / engine.piece_of[p].length_km / engine.piece_of[p].lanes
                       for p in pieces], axis=0)
        rates[lv] = released[lever_row[lv]]
        targets[lv] = dens[::per]
        measure[lv] = pieces
        caps[lv] = float(ramp.capacity)
    return rates, targets, measure, caps


def make(name: str, engine: Engine, plant: Engine, cs, plan_parts, seed: int, storage: bool = False):
    rates, targets, measure, caps = plan_parts
    if name == "no control":
        return None
    if name == "ALINEA":
        return CorridorBridge(plant, cs).controller(make_alinea())
    if name == "plan, open loop":
        return PlanSchedule(rates)
    if name == "plan + feedback":
        return PlanTracking(rates, targets, measure, caps, gain=TRACK_GAIN)
    if name == "MPC":
        model = engine.jax("fraction", MPC["plan_period_s"], drop=True, storage=storage)  # forecast: the nominal demand
        return RecedingHorizon(model, MPC["horizon_s"], MPC["every_s"], MPC["evaluations"], MPC["popsize"],
                               MPC["sigma0"], seed=seed)
    raise ValueError(name)


def score(run, plant: Engine, cs, ff: float) -> dict:
    res = CorridorBridge(plant, cs).result(run)
    return {"delay": tts(run) - ff, "ramp_queue_veh_h": float(res.ramp_queue.sum() * plant.dt / 3600),
            "max_ramp_queue_veh": float(res.ramp_queue.max()),
            "left_at_horizon": run.metrics["vehicles_left_at_horizon"]}


def plot_noise(path: Path, res: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), dpi=130)
    for ax, scenario in zip(axes, SCENARIOS):
        r = res[scenario]
        for i, name in enumerate(CONTROLLERS):
            vals = [x[name]["delay"] for x in r["realisations"]]
            y = np.full(len(vals), i) + np.linspace(-0.15, 0.15, len(vals))
            ax.scatter(vals, y, s=14, color=COLOURS[name], alpha=0.75)
            ax.plot([np.median(vals)] * 2, [i - 0.3, i + 0.3], color=COLOURS[name], lw=2)
            ax.scatter([r["nominal"][name]["delay"]], [i], marker="D", s=40, facecolor="white",
                       edgecolor="k", zorder=3, label="nominal demand" if i == 0 else None)
        ax.set_yticks(range(len(CONTROLLERS)), CONTROLLERS, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel(f"delay, vehicle-hours (dots: {REALISATIONS} demand realisations; bar: median)")
        ax.set_title(f"{scenario} peak, 10% drop: controllers planned on nominal demand", fontsize=9)
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_nominal(path: Path, runs: dict) -> None:
    names = ("ALINEA", "plan, open loop", "MPC")
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), dpi=130)
    lanes = np.array(CORRIDOR.lanes, float)
    for col, name in enumerate(names):
        res = runs[name]
        ax = axes[0, col]
        n = min(len(res.t_s), int(300 * 60 / DT))
        ext = (0, CORRIDOR.n_cells * CORRIDOR.cell_km, n * DT / 60, 0)
        im = ax.imshow(res.density[:n] / lanes, aspect="auto", extent=ext, cmap="magma_r", vmin=0, vmax=120)
        ax.set_xlabel("km")
        ax.set_ylabel("minute")
        ax.set_title(f"normal peak, nominal demand: {name} ({res.metrics['total_time_spent_veh_h']:,.0f} veh-h "
                     "spent)", fontsize=9)
        fig.colorbar(im, ax=ax, label="veh/km/lane")
        ax = axes[1, col]
        per = int(round(60 / DT))
        for j, ramp in enumerate(CORRIDOR.on_ramps):
            flow = res.ramp_flow[: n - n % per, j].reshape(-1, per).mean(1)
            ax.plot(np.arange(len(flow)), flow, lw=1, label=f"released, ramp at km {ramp.cell * CORRIDOR.cell_km:g}")
        ax.set_xlim(0, 300)
        ax.set_ylim(0, 1900)
        ax.set_xlabel("minute")
        ax.set_ylabel("veh/h per minute")
        ax.legend(fontsize=7)
        ax2 = ax.twinx()
        ax2.plot(np.arange(n) * DT / 60, res.ramp_queue[:n].sum(1), color="k", ls=":", lw=1)
        ax2.set_ylabel("vehicles queued on all ramps (dotted)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def evaluate(raw: dict, plans: dict, storage: bool = False):
    """Every controller on the nominal demand and each realisation, per peak.
    ``plans``: fraction plan (1-minute periods) per peak. ``storage``: keep
    ramp queues within storage in the plant and in every model.
    Returns (results, nominal-demand corridor results for playback)."""
    res, playback = {}, {}
    for scenario, variant in SCENARIOS.items():
        sc = spec.from_dict(raw, variant)
        cs = spec.to_corridor(sc)
        engine = Engine(sc, dt_s=DT, horizon_s=HORIZON_S)
        parts = plan_controllers(engine, cs, np.asarray(plans[scenario]), storage)
        rng = np.random.default_rng(2026)
        worlds = [("nominal", engine)] + [
            (f"realisation {i + 1}", engine.with_demand(demand_factors(engine, rng, **NOISE)))
            for i in range(REALISATIONS)]
        r = {"nominal": None, "realisations": [], "mpc_seconds": []}
        for label, plant in worlds:
            ff = tts(plant.free_flow().run())
            row = {}
            for name in CONTROLLERS:
                ctrl = make(name, engine, plant, cs, parts, seed=1, storage=storage)
                t0 = time.perf_counter()
                run = plant.run(ctrl, drop="ltm", storage=storage)
                row[name] = score(run, plant, cs, ff)
                if name == "MPC":
                    r["mpc_seconds"].append(time.perf_counter() - t0)
                if label == "nominal":
                    playback.setdefault(scenario, {})[name] = CorridorBridge(plant, cs).result(run)
            row["free_flow_veh_h"] = ff
            print(f"{scenario} {label}: " + ", ".join(f"{n} {row[n]['delay']:,.0f}" for n in CONTROLLERS),
                  flush=True)
            if label == "nominal":
                r["nominal"] = row
            else:
                r["realisations"].append(row)
        r["summary"] = {n: {"median": float(np.median([x[n]["delay"] for x in r["realisations"]])),
                            "mean": float(np.mean([x[n]["delay"] for x in r["realisations"]])),
                            "min": float(np.min([x[n]["delay"] for x in r["realisations"]])),
                            "max": float(np.max([x[n]["delay"] for x in r["realisations"]])),
                            "worst_max_ramp_queue_veh": float(max(x[n]["max_ramp_queue_veh"]
                                                                  for x in r["realisations"]))}
                        for n in CONTROLLERS}
        res[scenario] = r
    return res, playback


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = json.loads(SCENARIO.read_text())
    s3 = json.loads(S3_RESULTS.read_text())["results"]
    res, playback = evaluate(raw, {s: s3[s]["plan_fraction"] for s in SCENARIOS})

    plot_noise(OUT / "fig_s4_noise.png", res)
    plot_nominal(OUT / "fig_s4_nominal.png", playback["normal"])
    ff = res["normal"]["nominal"]["free_flow_veh_h"]
    write_playback(
        OUT / "s4_playback.html",
        title="S4 playback: closed-loop metering with a 10% capacity drop (nominal demand)",
        corridor=CORRIDOR,
        runs={s: {n: playback[s][n] for n in CONTROLLERS[1:]} for s in SCENARIOS},
        scenario_labels={"normal": "Normal peak", "incident": "Peak with incident (km 4.5, min 45-75)"},
        incidents={"incident": [INCIDENT]},
        free_flow_veh_h=ff,
    )
    record = {
        "experiment": "S4",
        "question": "With a capacity drop in the model, does closing the loop (plan tracking or MPC) keep the "
                    "gains of optimised metering when the demand differs from the forecast?",
        "method": "E1 on UNsim with the van der Gun drop. Controllers planned on nominal demand: ALINEA (E1 "
                  "tuning), S3's polished plan as per-minute meter rates (open loop), the same plan plus "
                  "integral feedback on its predicted densities (Papamichail et al., 2010), and MPC (CMA-ES "
                  "re-optimisation of a 10-minute fraction plan over a 2-hour horizon every 10 minutes, "
                  "warm-started, from the true state). Plant: nominal demand and random realisations.",
        "settings": {"realisations": REALISATIONS, "noise": NOISE, "mpc": MPC, "track_gain": TRACK_GAIN,
                     "measure_cells": {str(k): v for k, v in MEASURE_CELLS.items()},
                     "capacity_drop": CORRIDOR.capacity_drop, "dt_s": DT, "horizon_s": HORIZON_S,
                     "noise_rng_seed": 2026},
        "scenario": "scenarios/e1_corridor.json",
        "plans_from": "results/s3/s3_metering_with_drop.json",
        "results": res,
        "code_version": code_version(),
    }
    with open(OUT / "s4_closed_loop_metering.json", "w", newline="\n") as f:
        json.dump(record, f, indent=2)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
