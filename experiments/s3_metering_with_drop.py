"""S3: optimal metering when the model has a capacity drop.

S2 found that gradient descent on the meter plan settles about 10% below
ALINEA but cannot hold its best plans: with a capacity drop, total time spent
jumps where a queue clears or a link breaks down, and the gradient does not
see the jump (docs/ltm-capacity-drop-s2.md, finding 4). Literature:

* Cao, Nilsson and Coogan (2021): with a drop, the optimal plan first clears
  the bottleneck, then holds it just below breakdown; controllers that ignore
  the drop can be far from optimal; the exact problem is a mixed-integer
  program (too large for E1: 6,190 s on 8 cells).
* Suh, Simchowitz, Zhang and Tedrake (2022): exact gradients are biased at
  discontinuities; zeroth-order estimates see them but need few dimensions.

So S3 searches coarse plans (10-minute periods) with CMA-ES (Hansen, 2016),
zeroth order and batched in JAX, then refines the best plan to 1-minute
periods and polishes it with gradients, keeping the best plan. Each plan is
also scored under small random perturbations, to see whether it is robust or
sits on a knife edge.

Run from lab/:  python -m experiments.s3_metering_with_drop
Writes results/s3/ (JSON and figures). About 20 minutes on a laptop CPU.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import jax
import matplotlib.pyplot as plt

from experiments.e1_metering import CORRIDOR, make_alinea
from ripple_lab import scenario as spec
from ripple_lab.engine_unsim import CorridorBridge, Engine, optimise, optimise_cma, refine
from ripple_lab.provenance import code_version

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / "results" / "s3"
SCENARIO = LAB / "scenarios" / "e1_corridor.json"
DT = 10.0
HORIZON_S = 6 * 3600.0
SCENARIOS = {"normal": None, "incident": "incident"}
COARSE_S, FINE_S = 600.0, 60.0  # control periods searched and polished
CMA_EVALUATIONS, CMA_POPSIZE, CMA_SEEDS = 12800, 32, (1, 2)
POLISH_ITERATIONS, POLISH_LR = 300, 0.002
GD_ITERATIONS = 300  # S2's descent, repeated as a baseline
NOISE_SD, NOISE_SAMPLES = 0.01, 32  # fraction units, on the 1-minute plan
COLOURS = {"ALINEA": "#7f3c8d", "gradient (S2)": "#e0a458", "CMA-ES": "#2a7ab9", "CMA-ES + polish": "#c8641e"}


def tts(run) -> float:
    return run.metrics["total_time_spent_veh_h"]


def perturbed(model, plan, key) -> np.ndarray:
    eps = jax.random.normal(key, (NOISE_SAMPLES,) + plan.shape)
    xs = model.jnp.clip(model.jnp.asarray(plan)[None] + NOISE_SD * eps, 0.0, 1.0)
    return np.array(model.batch_loss(xs))


def plot_progress(path: Path, res: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), dpi=130)
    for ax, scenario in zip(axes, SCENARIOS):
        r = res[scenario]
        for seed, ls in zip(CMA_SEEDS, ("-", "--")):
            h = np.array(r["cma"][str(seed)]["history"])
            ax.plot(np.arange(1, len(h) + 1) * CMA_POPSIZE, h, color=COLOURS["CMA-ES"], ls=ls, lw=1.2,
                    label=f"CMA-ES, 10-min plan, seed {seed} (best so far)")
        ax.axhline(r["delay"]["no control"], color="0.3", ls="-.", lw=1, label=f"no control {r['delay']['no control']:,.0f}")
        for key in ("ALINEA", "gradient (S2)", "CMA-ES + polish"):
            ax.axhline(r["delay"][key], color=COLOURS[key], ls=":" if key != "CMA-ES + polish" else "-", lw=1.2,
                       label=f"{key} {r['delay'][key]:,.0f}")
        ax.axhline(r["delay"]["no-drop optimum (lower bound)"], color="0.5", ls=":", lw=1,
                   label=f"lower bound {r['delay']['no-drop optimum (lower bound)']:,.0f}")
        ax.set_xlabel("simulations")
        ax.set_ylabel("delay, vehicle-hours")
        ax.set_title(f"{scenario} peak: metering plan search with a 10% drop in the model", fontsize=9)
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_robustness(path: Path, res: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), dpi=130)
    for ax, scenario in zip(axes, SCENARIOS):
        r = res[scenario]["robustness"]
        names = list(r)
        ax.boxplot([r[n]["samples"] for n in names], vert=False, widths=0.5)
        ax.scatter([r[n]["plan"] for n in names], np.arange(1, len(names) + 1), color="#c8641e", zorder=3,
                   label="the plan itself")
        ax.set_yticks(np.arange(1, len(names) + 1), names, fontsize=8)
        ax.set_xlabel(f"delay, vehicle-hours ({NOISE_SAMPLES} perturbations, sd {NOISE_SD} per minute)")
        ax.set_title(f"{scenario} peak: does the plan survive small changes?", fontsize=9)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_plans(path: Path, res: dict, engines: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 7.5), dpi=130)
    lanes = np.array(CORRIDOR.lanes, float)
    for col, scenario in enumerate(SCENARIOS):
        r = res[scenario]
        ax = axes[0, col]
        rel = np.array(r["released_veh_h"])
        for j, cell in enumerate(c.cell for c in CORRIDOR.on_ramps):
            ax.step(np.arange(rel.shape[1]), rel[j], where="post", label=f"ramp at km {cell * CORRIDOR.cell_km:g}")
        ax.set_xlim(0, 300)
        ax.set_xlabel("minute")
        ax.set_ylabel("released, veh/h")
        ax.set_title(f"{scenario} peak: best plan, what each meter released", fontsize=9)
        ax.legend(fontsize=7)
        ax = axes[1, col]
        d = np.array(r["density_best"])
        ext = (0, CORRIDOR.n_cells * CORRIDOR.cell_km, d.shape[0] * DT / 60, 0)
        im = ax.imshow(d / lanes, aspect="auto", extent=ext, cmap="magma_r", vmin=0, vmax=120)
        ax.set_xlabel("km")
        ax.set_ylabel("minute")
        ax.set_title(f"{scenario} peak: density under the best plan", fontsize=9)
        fig.colorbar(im, ax=ax, label="veh/km/lane")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = json.loads(SCENARIO.read_text())
    res, engines = {}, {}
    key = jax.random.PRNGKey(0)
    for scenario, variant in SCENARIOS.items():
        sc = spec.from_dict(raw, variant)
        cs = spec.to_corridor(sc)
        engine = Engine(sc, dt_s=DT, horizon_s=HORIZON_S)
        engines[scenario] = engine
        ff = tts(engine.free_flow().run())
        fine = engine.jax("fraction", FINE_S, drop=True)
        coarse = engine.jax("fraction", COARSE_S, drop=True)
        plain = engine.jax("fraction", FINE_S)
        r = {"delay": {}, "cma": {}, "robustness": {}}
        r["delay"]["no control"] = tts(engine.run(drop="ltm")) - ff
        r["delay"]["ALINEA"] = tts(engine.run(CorridorBridge(engine, cs).controller(make_alinea()), drop="ltm")) - ff
        _, bound, _, _ = optimise(plain, GD_ITERATIONS)
        r["delay"]["no-drop optimum (lower bound)"] = bound - ff
        gd_plan, gd, gd_hist, _ = optimise(fine, GD_ITERATIONS)
        r["delay"]["gradient (S2)"] = gd - ff
        r["delay"]["gradient (S2), median of last 100"] = float(np.median(gd_hist[-100:])) - ff
        print(f"{scenario}: no control {r['delay']['no control']:,.1f}, ALINEA {r['delay']['ALINEA']:,.1f}, "
              f"gradient {gd - ff:,.1f}, bound {bound - ff:,.1f}", flush=True)

        best_cma, best_plan = np.inf, None
        for seed in CMA_SEEDS:
            plan, val, hist, sec = optimise_cma(coarse, CMA_EVALUATIONS, CMA_POPSIZE, seed=seed)
            r["cma"][str(seed)] = {"delay": val - ff, "seconds": sec, "history": [h - ff for h in hist]}
            print(f"  CMA-ES seed {seed}: {val - ff:,.1f} ({sec:.0f} s)", flush=True)
            if val < best_cma:
                best_cma, best_plan = val, plan
        r["delay"]["CMA-ES"] = best_cma - ff
        polished, pol, pol_hist, sec = optimise(fine, POLISH_ITERATIONS, POLISH_LR,
                                                x0=refine(best_plan, COARSE_S, fine))
        r["delay"]["CMA-ES + polish"] = pol - ff
        r["polish"] = {"seconds": sec, "history_every_10": [h - ff for h in pol_hist[::10]]}
        print(f"  polished: {pol - ff:,.1f} ({sec:.0f} s)", flush=True)

        for name, plan in (("gradient (S2)", gd_plan), ("CMA-ES", np.array(refine(best_plan, COARSE_S, fine))),
                           ("CMA-ES + polish", polished)):
            key, sub = jax.random.split(key)
            samples = perturbed(fine, plan, sub) - ff
            r["robustness"][name] = {"plan": float(fine.loss(fine.jnp.asarray(plan))) - ff,
                                     "median": float(np.median(samples)), "samples": samples.tolist()}
            print(f"  {name}: plan {r['robustness'][name]['plan']:,.1f}, perturbed median "
                  f"{np.median(samples):,.1f} (range {samples.min():,.0f}-{samples.max():,.0f})", flush=True)

        s = fine.counts(fine.jnp.asarray(polished))
        cells = [engine.index[p] for p in CorridorBridge(engine, cs).cell_piece]
        occ = (np.array(s.cum_arrival) - np.array(s.cum_departure))[cells, : engine.tsize]
        r["density_best"] = (occ / CORRIDOR.cell_km).T[: int(300 * 60 / DT)].round(2).tolist()
        r["released_veh_h"] = fine.released(polished).round(1).tolist()
        r["plan_fraction"] = np.asarray(polished).round(4).tolist()
        res[scenario] = r

    plot_progress(OUT / "fig_s3_progress.png", res)
    plot_robustness(OUT / "fig_s3_robustness.png", res)
    plot_plans(OUT / "fig_s3_plans.png", res, engines)
    record = {
        "experiment": "S3",
        "question": "Can a search that sees breakdowns find and hold good metering plans when the model has a "
                    "capacity drop?",
        "method": "CMA-ES on 10-minute fraction plans (batched JAX simulations), then refine to 1-minute plans "
                  "and polish with projected Adam keeping the best plan; robustness under Gaussian perturbations",
        "settings": {"coarse_period_s": COARSE_S, "fine_period_s": FINE_S, "cma_evaluations": CMA_EVALUATIONS,
                     "cma_popsize": CMA_POPSIZE, "cma_seeds": CMA_SEEDS, "polish_iterations": POLISH_ITERATIONS,
                     "polish_lr": POLISH_LR, "noise_sd": NOISE_SD, "noise_samples": NOISE_SAMPLES,
                     "capacity_drop": CORRIDOR.capacity_drop},
        "scenario": "scenarios/e1_corridor.json",
        "results": {s: {k: v for k, v in r.items() if k != "density_best"} for s, r in res.items()},
        "code_version": code_version(),
    }
    with open(OUT / "s3_metering_with_drop.json", "w", newline="\n") as f:
        json.dump(record, f, indent=2)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
