"""S5: S3 and S4 again, with ramp queues kept within storage.

S4 found MPC robust under demand noise, but its gain over ALINEA leaned on
ramp storage that ALINEA is not allowed: the optimisers held up to about
1,500 vehicles on the ramps, ALINEA at most 120 per ramp
(docs/closed-loop-metering-s4.md, finding 5). E1 declares 120 vehicles of
storage per ramp (``rpl_storage``) and a ``ramp_storage`` guardrail.

Here every model and every plant run uses the engine's storage guardrail
(``storage=True``): each step, a meter releases at least what keeps the
vehicles at its ramp within storage, the queue override of Smaragdis and
Papageorgiou (2003) that ALINEA already applies per minute, and the hard
queue limits of optimal-control metering (Kotsialos and Papageorgiou's AMOC).
Controllers optimise on top of it. Then:

1. the no-drop optimum with storage (a lower bound), by gradient descent;
2. S3's search (CMA-ES on 10-minute plans, gradient polish) with storage;
3. S4's closed-loop comparison under demand noise, with storage.

Run from lab/:  python -m experiments.s5_metering_with_storage
Writes results/s5/ (JSON, figures, playback). About an hour on a laptop CPU.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.e1_metering import CORRIDOR, INCIDENT, make_alinea
from experiments.s4_closed_loop_metering import (CONTROLLERS, COLOURS, DT, HORIZON_S, MPC, NOISE, REALISATIONS,
                                                 SCENARIOS, evaluate, plot_nominal, plot_noise)
from ripple_lab import scenario as spec
from ripple_lab.engine_unsim import CorridorBridge, Engine, optimise, optimise_cma, refine
from ripple_lab.playback import write_playback
from ripple_lab.provenance import code_version

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / "results" / "s5"
SCENARIO = LAB / "scenarios" / "e1_corridor.json"
S4_RESULTS = LAB / "results" / "s4" / "s4_closed_loop_metering.json"
COARSE_S, FINE_S = 600.0, 60.0
CMA_EVALUATIONS, CMA_POPSIZE, CMA_SEEDS = 12800, 32, (1, 2)
POLISH_ITERATIONS, POLISH_LR = 300, 0.002
BOUND_ITERATIONS = 300


def tts(run) -> float:
    return run.metrics["total_time_spent_veh_h"]


def plan_search(raw: dict) -> dict:
    """S3's search with storage, per peak."""
    out = {}
    for scenario, variant in SCENARIOS.items():
        sc = spec.from_dict(raw, variant)
        cs = spec.to_corridor(sc)
        engine = Engine(sc, dt_s=DT, horizon_s=HORIZON_S)
        ff = tts(engine.free_flow().run())
        fine = engine.jax("fraction", FINE_S, drop=True, storage=True)
        coarse = engine.jax("fraction", COARSE_S, drop=True, storage=True)
        r = {"delay": {}, "cma": {}}
        r["delay"]["no control"] = tts(engine.run(drop="ltm", storage=True)) - ff
        alinea = engine.run(CorridorBridge(engine, cs).controller(make_alinea()), drop="ltm", storage=True)
        r["delay"]["ALINEA"] = tts(alinea) - ff
        for key, model in (("no-drop optimum, storage (lower bound)", engine.jax("fraction", FINE_S, storage=True)),
                           ("no-drop optimum, unlimited storage", engine.jax("fraction", FINE_S))):
            _, val, _, _ = optimise(model, BOUND_ITERATIONS)
            r["delay"][key] = val - ff
        best_val, best_plan = np.inf, None
        for seed in CMA_SEEDS:
            plan, val, hist, sec = optimise_cma(coarse, CMA_EVALUATIONS, CMA_POPSIZE, seed=seed)
            r["cma"][str(seed)] = {"delay": val - ff, "seconds": sec, "history": [h - ff for h in hist]}
            print(f"{scenario}: CMA-ES seed {seed}: {val - ff:,.1f} ({sec:.0f} s)", flush=True)
            if val < best_val:
                best_val, best_plan = val, plan
        r["delay"]["CMA-ES"] = best_val - ff
        polished, pol, _, _ = optimise(fine, POLISH_ITERATIONS, POLISH_LR, x0=refine(best_plan, COARSE_S, fine))
        r["delay"]["CMA-ES + polish"] = pol - ff
        r["plan_fraction"] = np.asarray(polished).round(6).tolist()
        r["free_flow_veh_h"] = ff
        print(f"{scenario}: " + ", ".join(f"{k} {v:,.1f}" for k, v in r["delay"].items()), flush=True)
        out[scenario] = r
    return out


def plot_storage_effect(path: Path, s4: dict, s5: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=130)
    y = np.arange(len(CONTROLLERS))
    for ax, scenario in zip(axes, SCENARIOS):
        free = [s4[scenario]["summary"][n]["median"] for n in CONTROLLERS]
        held = [s5[scenario]["summary"][n]["median"] for n in CONTROLLERS]
        ax.barh(y - 0.2, free, height=0.38, color=[COLOURS[n] for n in CONTROLLERS], alpha=0.35,
                label="unlimited ramp storage (S4)")
        ax.barh(y + 0.2, held, height=0.38, color=[COLOURS[n] for n in CONTROLLERS],
                label="120 vehicles per ramp (S5)")
        for yi, v in zip(y, held):
            ax.text(v, yi + 0.2, f" {v:,.0f}", va="center", fontsize=7)
        ax.set_yticks(y, CONTROLLERS, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel(f"median delay over {REALISATIONS} demand realisations, vehicle-hours")
        ax.set_title(f"{scenario} peak: what ramp storage limits cost each controller", fontsize=9)
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = json.loads(SCENARIO.read_text())
    search = plan_search(raw)
    res, playback = evaluate(raw, {s: search[s]["plan_fraction"] for s in SCENARIOS}, storage=True)
    s4 = json.loads(S4_RESULTS.read_text())["results"]

    plot_noise(OUT / "fig_s5_noise.png", res)
    plot_nominal(OUT / "fig_s5_nominal.png", playback["normal"])
    plot_storage_effect(OUT / "fig_s5_storage_effect.png", s4, res)
    write_playback(
        OUT / "s5_playback.html",
        title="S5 playback: metering with a 10% capacity drop and 120 vehicles of storage per ramp",
        corridor=CORRIDOR,
        runs={s: {n: playback[s][n] for n in CONTROLLERS[1:]} for s in SCENARIOS},
        scenario_labels={"normal": "Normal peak", "incident": "Peak with incident (km 4.5, min 45-75)"},
        incidents={"incident": [INCIDENT]},
        free_flow_veh_h=res["normal"]["nominal"]["free_flow_veh_h"],
    )
    record = {
        "experiment": "S5",
        "question": "With ramp queues kept within storage for every controller, what is left of the gains of "
                    "optimised and model-predictive metering over ALINEA?",
        "method": "Engine storage guardrail (storage=True) in every model and plant run: each step a meter "
                  "releases at least what keeps the vehicles at its ramp within rpl_storage. Then S3's plan "
                  "search (CMA-ES on 10-minute plans, gradient polish) and S4's closed-loop comparison under "
                  "demand noise, unchanged otherwise.",
        "settings": {"storage_veh_per_ramp": 120, "coarse_period_s": COARSE_S, "fine_period_s": FINE_S,
                     "cma_evaluations": CMA_EVALUATIONS, "cma_popsize": CMA_POPSIZE, "cma_seeds": CMA_SEEDS,
                     "polish_iterations": POLISH_ITERATIONS, "polish_lr": POLISH_LR,
                     "bound_iterations": BOUND_ITERATIONS, "realisations": REALISATIONS, "noise": NOISE,
                     "mpc": MPC, "capacity_drop": CORRIDOR.capacity_drop, "dt_s": DT, "horizon_s": HORIZON_S},
        "scenario": "scenarios/e1_corridor.json",
        "plan_search": search,
        "closed_loop": res,
        "code_version": code_version(),
    }
    with open(OUT / "s5_metering_with_storage.json", "w", newline="\n") as f:
        json.dump(record, f, indent=2)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
