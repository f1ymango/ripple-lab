"""S1 engine spike: can UNsim (Seo, 2026) run Ripple's corridor experiments?

UNsim is a link transmission model (LTM) in Python and JAX with automatic
differentiation. On the E1 corridor (scenarios/e1_corridor.json) we check:

1. Fidelity. With one UNsim link per 0.5 km cell, does it reproduce our cell
   transmission model (CTM) when capacity drop is off (UNsim has none)?
2. Levers. Can metering and incidents be driven from outside, step by step,
   and can ALINEA run in the loop?
3. Capacity drop. Can our CTM's drop rule be bolted on from outside?
4. Gradients. Are the gradients of total time spent right, and does gradient
   descent on a metering plan get close to E1b's optimal-control LP bound?
   Meters as rates (veh/h) and as fractions (Reilly et al., 2015) are both run.

The UNsim side goes through ripple_lab.engine_unsim, the lab's engine adapter.

Run from lab/:  python -m experiments.s1_unsim_spike
Writes results/s1/ (JSON, figures and a side-by-side playback page).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import jax
import matplotlib.pyplot as plt
import unsim

from experiments.e1_metering import CORRIDOR, DEMAND, INCIDENT, make_alinea
from ripple_lab import scenario as spec
from ripple_lab.corridor import Result, simulate
from ripple_lab.engine_unsim import CorridorBridge, Engine, JaxModel, optimise
from ripple_lab.playback import write_playback
from ripple_lab.provenance import code_version

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / "results" / "s1"
SCENARIO = LAB / "scenarios" / "e1_corridor.json"
E1B_JSON = LAB / "results" / "e1b" / "e1b_mainstream.json"
DT = 10.0  # s, the same step as our CTM
HORIZON_S = 6 * 3600.0  # demand ends at 4 h; the corridor empties well before 6 h
SCENARIOS = {"normal": None, "incident": "incident"}
NO_DROP = replace(CORRIDOR, capacity_drop=0.0)
OPT_ITERATIONS = 300
LR = {"rate": 25.0, "fraction": 0.02}  # per Adam step: veh/h, share


def gradient_check(model: JaxModel, at: float, eps: float, n_checks: int = 12):
    """Autodiff against central finite differences at a plan that meters,
    on the entries with the largest gradients."""
    x = jax.numpy.full_like(model.no_metering(), at)
    _, g = model.loss_and_grad(x)
    g = np.array(g)
    rows = []
    for f in np.argsort(-np.abs(g).ravel())[:n_checks]:
        j, k = np.unravel_index(f, g.shape)
        e = jax.numpy.zeros_like(x).at[j, k].set(eps)
        fd = (float(model.loss(x + e)) - float(model.loss(x - e))) / (2 * eps)
        rows.append({"meter": int(j), "minute": int(k), "autodiff": float(g[j, k]), "finite_difference": fd})
    return rows


def delay(r: Result, ff: float) -> float:
    return r.metrics["total_time_spent_veh_h"] - ff


def plot_time_space(path: Path, pairs: dict, title: str) -> None:
    """pairs: row label -> (ours Result, UNsim Result)."""
    fig, axes = plt.subplots(len(pairs), 3, figsize=(15, 3.3 * len(pairs)), dpi=130, squeeze=False)
    kc = CORRIDOR.critical_lane_density
    lanes = np.array(CORRIDOR.lanes, float)
    for row, (label, (a, b)) in enumerate(pairs.items()):
        n = min(len(a.t_s), len(b.t_s))
        ka, kb = a.density[:n] / lanes, b.density[:n] / lanes
        ext = (0, CORRIDOR.n_cells * CORRIDOR.cell_km, n * DT / 60, 0)
        for col, (data, name) in enumerate(((ka, "our CTM"), (kb, "UNsim"))):
            ax = axes[row, col]
            im = ax.imshow(data, aspect="auto", extent=ext, cmap="magma_r", vmin=0, vmax=120)
            ax.set_title(f"{label}: {name}", fontsize=9)
            ax.set_xlabel("km")
            ax.set_ylabel("minute")
            fig.colorbar(im, ax=ax, label="veh/km/lane")
        ax = axes[row, 2]
        diff = kb - ka
        lim = max(5.0, float(np.percentile(np.abs(diff), 99.5)))
        im = ax.imshow(diff, aspect="auto", extent=ext, cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set_title(f"{label}: UNsim minus CTM (critical density {kc:.0f})", fontsize=9)
        ax.set_xlabel("km")
        fig.colorbar(im, ax=ax, label="veh/km/lane")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_delays(path: Path, table: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), dpi=130)
    for ax, scenario in zip(axes, SCENARIOS):
        rows = [r for r in table if r["scenario"] == scenario]
        x = np.arange(len(rows))
        ours = [r["ours"] for r in rows]
        theirs = [r["unsim"] for r in rows]
        ax.bar(x - 0.2, ours, 0.4, label="our CTM (LP bound for 'optimal')", color="#9aa5b1")
        ax.bar(x + 0.2, theirs, 0.4, label="UNsim", color="#c8641e")
        for xi, (a, b) in enumerate(zip(ours, theirs)):
            for off, val in ((-0.2, a), (0.2, b)):
                ax.text(xi + off, val, f"{val:,.0f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x, [r["case"].replace(", ", "\n") for r in rows], fontsize=8)
        ax.set_ylabel("delay, vehicle-hours")
        ax.set_title(f"{scenario} peak", fontsize=10)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("S1: the same corridor in both engines (delay = time spent minus free-flow time)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_optimisation(path: Path, opt: dict, checks: dict, lp: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4), dpi=130)
    ax = axes[0]
    for scenario, colour in zip(SCENARIOS, ("#c8641e", "#7f3c8d")):
        ax.plot(opt[scenario]["fraction"]["history"], color=colour,
                label=f"{scenario}: meter as a fraction (Reilly et al.)")
        ax.plot(opt[scenario]["rate"]["history"], color=colour, ls="--", lw=1,
                label=f"{scenario}: meter as a rate (gradient zero, stuck)")
        ax.axhline(lp[scenario], color=colour, ls=":", label=f"{scenario}: CTM LP bound {lp[scenario]:,.0f}")
    ax.set_xlabel("iteration")
    ax.set_ylabel("delay, vehicle-hours")
    ax.set_title("Metering plan by gradient descent through UNsim (no drop)", fontsize=9)
    ax.legend(fontsize=6)
    ax = axes[1]
    plan = opt["incident"]["fraction"]["released"]
    minutes = np.arange(plan.shape[1])
    for j, cell in enumerate(r.cell for r in CORRIDOR.on_ramps):
        ax.step(minutes, plan[j], where="post", label=f"ramp at km {cell * CORRIDOR.cell_km:g}")
    ax.axvspan(INCIDENT.start_s / 60, INCIDENT.end_s / 60, color="#d0021b", alpha=0.1, label="incident")
    ax.set_xlim(0, 300)
    ax.set_xlabel("minute")
    ax.set_ylabel("released flow, veh/h")
    ax.set_title("Optimised plan, incident peak: what each meter released", fontsize=9)
    ax.legend(fontsize=7)
    ax = axes[2]
    for name, marker in (("rate", "o"), ("fraction", "s")):
        a = np.array([c["autodiff"] for c in checks[name]])
        f = np.array([c["finite_difference"] for c in checks[name]])
        scale = max(np.abs(f).max(), 1e-12)
        ax.scatter(f / scale, a / scale, marker=marker, label=f"{name} control", alpha=0.7)
    ax.plot([-1, 1], [-1, 1], color="0.5", ls="--", lw=1)
    ax.set_xlabel("finite difference (scaled to largest)")
    ax.set_ylabel("autodiff (same scale)")
    ax.set_title("Gradient check: 12 largest entries, incident peak", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    wide = replace(NO_DROP, lanes=tuple(10 * l for l in NO_DROP.lanes),
                   on_ramps=tuple(replace(r, capacity=1e6) for r in NO_DROP.on_ramps))
    ff_ours = simulate(wide, DEMAND).metrics["total_time_spent_veh_h"]
    lp_all = json.loads(E1B_JSON.read_text())["bounds"]
    lp = {s: lp_all[s]["lp_free"]["delay_veh_h"] for s in SCENARIOS}

    runs: dict[str, dict[str, Result]] = {s: {} for s in SCENARIOS}
    table, timing, opt, checks = [], {}, {}, {}
    for scenario, variant in SCENARIOS.items():
        sc = spec.load(SCENARIO, variant)
        cs = spec.to_corridor(sc)
        engine = Engine(sc, dt_s=DT, horizon_s=HORIZON_S)
        bridge = CorridorBridge(engine, cs)
        ff_unsim = engine.free_flow().run().metrics["total_time_spent_veh_h"]
        print(f"{scenario}: free-flow time CTM {ff_ours:,.2f}, UNsim {ff_unsim:,.2f} veh-h")
        cases = [("no control, no drop", NO_DROP, False, 0.0),
                 ("ALINEA, no drop", NO_DROP, True, 0.0),
                 ("no control, 10% drop", CORRIDOR, False, CORRIDOR.capacity_drop),
                 ("ALINEA, 10% drop", CORRIDOR, True, CORRIDOR.capacity_drop)]
        for case, corridor, controlled, drop in cases:
            ours = simulate(corridor, DEMAND, make_alinea() if controlled else None, cs.incidents)
            run = engine.run(bridge.controller(make_alinea()) if controlled else None,
                             drop="ctm" if drop else None)
            theirs = bridge.result(run)
            timing[f"python_{scenario}_{case}"] = run.seconds
            runs[scenario][f"CTM: {case}"] = ours
            runs[scenario][f"UNsim: {case}"] = theirs
            table.append({"scenario": scenario, "case": case,
                          "ours": delay(ours, ff_ours), "unsim": delay(theirs, ff_unsim)})
            print(f"  {case:22s} CTM {delay(ours, ff_ours):8,.1f}  UNsim {delay(theirs, ff_unsim):8,.1f}")

        # JAX (no drop): agreement with Python mode, speed, gradients, optimisation
        models = {c: engine.jax(c) for c in ("rate", "fraction")}
        rate = models["rate"]
        x0 = rate.no_metering()
        t0 = time.perf_counter()
        first = float(rate.loss(x0))
        timing[f"jax_compile_and_forward_{scenario}"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        float(rate.loss(x0))
        timing[f"jax_forward_{scenario}"] = time.perf_counter() - t0
        rate.loss_and_grad(x0)
        t0 = time.perf_counter()
        jax.block_until_ready(rate.loss_and_grad(x0))
        timing[f"jax_forward_and_gradient_{scenario}"] = time.perf_counter() - t0
        python_tts = runs[scenario]["UNsim: no control, no drop"].metrics["total_time_spent_veh_h"]
        print(f"  JAX vs Python, no control: {first:,.4f} vs {python_tts:,.4f} veh-h")
        if scenario == "incident":
            checks = {"rate": gradient_check(rate, at=1200.0, eps=5.0),
                      "fraction": gradient_check(models["fraction"], at=0.6, eps=1e-4)}
        opt[scenario] = {"jax_minus_python_veh_h": first - python_tts}
        for name, model in models.items():
            plan, best, history, seconds = optimise(model, OPT_ITERATIONS, LR[name])
            timing[f"optimise_{name}_{scenario}"] = seconds
            opt[scenario][name] = {"delay": best - ff_unsim, "history": [h - ff_unsim for h in history],
                                   "released": model.released(plan)}
            print(f"  {name} control: gradient-optimised delay {best - ff_unsim:,.1f} "
                  f"(LP bound {lp[scenario]:,.1f}), {seconds:.0f} s")
        table.append({"scenario": scenario, "case": "optimal plan", "ours": lp[scenario],
                      "unsim": opt[scenario]["fraction"]["delay"]})

    plot_time_space(OUT / "fig_s1_time_space.png",
                    {"normal, no drop": (runs["normal"]["CTM: no control, no drop"],
                                         runs["normal"]["UNsim: no control, no drop"]),
                     "incident, no drop": (runs["incident"]["CTM: no control, no drop"],
                                           runs["incident"]["UNsim: no control, no drop"]),
                     "normal, 10% drop": (runs["normal"]["CTM: no control, 10% drop"],
                                          runs["normal"]["UNsim: no control, 10% drop"])},
                    "S1: density on the E1 corridor, our CTM vs UNsim (no control)")
    plot_delays(OUT / "fig_s1_delay.png", table)
    plot_optimisation(OUT / "fig_s1_optimisation.png", opt, checks, lp)
    write_playback(
        OUT / "s1_playback.html",
        title="S1 playback: the E1 corridor in our engine and in UNsim (10% capacity drop)",
        corridor=CORRIDOR,
        runs={s: {k: runs[s][k] for k in ("CTM: no control, 10% drop", "UNsim: no control, 10% drop",
                                          "CTM: ALINEA, 10% drop", "UNsim: ALINEA, 10% drop")}
              for s in SCENARIOS},
        scenario_labels={"normal": "Normal peak", "incident": "Peak with incident (km 4.5, min 45-75)"},
        incidents={"incident": [INCIDENT]},
        free_flow_veh_h=ff_ours,
    )

    record = {
        "experiment": "S1",
        "question": "Can UNsim run Ripple's corridor experiments, with our levers, and give usable gradients?",
        "engine": {"name": "UNsim", "version": getattr(unsim, "__version__", "0.16.0"), "jax": jax.__version__,
                   "licence": "Apache-2.0", "reference": "Seo (2026), arXiv:2604.11380",
                   "adapter": "ripple_lab/engine_unsim.py"},
        "scenario": "scenarios/e1_corridor.json",
        "mapping": "freeway links split into 0.5 km pieces (one per CTM cell); ramps as one-step point "
                   "elements; merge priority 3:1 (our 0.75); fixed diverge ratios; dt 10 s",
        "free_flow_time_veh_h": ff_ours,
        "delay_veh_h": table,
        "metrics": {s: {k: r.metrics for k, r in runs[s].items()} for s in SCENARIOS},
        "lp_bound_no_drop_free_storage_veh_h": lp,
        "optimisation": {s: {"jax_minus_python_veh_h": o["jax_minus_python_veh_h"], "iterations": OPT_ITERATIONS,
                             **{name: {"delay_veh_h": o[name]["delay"], "learning_rate": LR[name],
                                       "history_every_25": o[name]["history"][::25] + [o[name]["history"][-1]]}
                                for name in ("rate", "fraction")}}
                         for s, o in opt.items()},
        "optimised_released_veh_h_per_minute": {s: opt[s]["fraction"]["released"].round(1).tolist()
                                                for s in SCENARIOS},
        "gradient_check": checks,
        "timing_s": timing,
        "incident": asdict(INCIDENT),
        "code_version": code_version(),
    }
    with open(OUT / "s1_unsim_spike.json", "w", newline="\n") as f:
        json.dump(record, f, indent=2)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
