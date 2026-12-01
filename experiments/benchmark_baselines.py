"""Benchmark baselines: the first leaderboard rows (docs/benchmark-format.md).

Phase 1, benchmark layer. Every baseline is run through the Gymnasium
environment (ripple_lab.env.RippleEnv), the same way a submitted controller
would be: on E1 normal and incident, deterministic demand plus noisy demand
(S4's noise, seeds 0-4). Writes results/benchmark/leaderboard.json and a
figure.

Run from lab/ (needs the env extra):
    python -m experiments.benchmark_baselines     # a few minutes
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ripple_lab import scenario as spec
from ripple_lab.engine_unsim import CorridorBridge
from ripple_lab.env import RippleEnv
from ripple_lab.provenance import code_version

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / "results" / "benchmark"
SCEN = LAB / "scenarios"
NOISE = {"level_sd": 0.05, "block_sd": 0.05, "block_s": 600.0, "phi": 0.8}  # S4
NOISE_SEEDS = [0, 1, 2, 3, 4]
FORMAT = "ripple-leaderboard/0.1"
STORAGE_TOL_VEH = 1.0  # guardrail: a ramp may exceed its storage by less than one vehicle (sampling)


def paired(rows, variant):
    """Per controller: score minus no control's, seed by seed (mean, sd)."""
    rr = [r for r in rows if r["variant"] == variant]
    base = np.array(next(r for r in rr if r["controller"] == "no control")["noisy"]["scores_veh_h"])
    out = []
    for r in rr:
        d = np.array(r["noisy"]["scores_veh_h"]) - base
        out.append((r, float(d.mean()), float(d.std(ddof=1))))
    return out


def figure(rows):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for i, variant in enumerate(("normal", "incident")):
        pr = [x for x in paired(rows, variant) if x[0]["controller"] != "no control"]
        y = np.arange(len(pr))
        ok = [x[0]["noisy"]["storage_excess_max_veh"] < STORAGE_TOL_VEH for x in pr]
        ax[i].barh(y, [x[1] for x in pr], xerr=[x[2] for x in pr], capsize=3,
                   color=["C0" if o else "C3" for o in ok])
        ax[i].set_yticks(y, [x[0]["controller"] for x in pr], fontsize=8)
        ax[i].invert_yaxis()
        ax[i].axvline(0, color="k", lw=0.8)
        ax[i].set_xscale("symlog", linthresh=500)
        ax[i].set(xlabel="score minus no control, veh-h (5 paired noisy seeds; below 0 is better)",
                  title=f"E1 {variant}: baselines (red: ramp storage exceeded)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_baselines.png", dpi=130)


def baselines(env, sc):
    """name -> policy(env) -> action, built fresh per episode."""
    from experiments.e1_metering import make_alinea

    def fixed(rate):
        return lambda: (lambda env: env.levers_to_act({lv: rate for lv in env.engine.meters}))

    def alinea():
        state = {}

        def act(env):
            if state.get("engine") is not env.engine:  # a new episode may bring new demand
                state["engine"] = env.engine
                state["ctrl"] = CorridorBridge(env.engine, spec.to_corridor(sc)).controller(make_alinea())
            return env.levers_to_act(state["ctrl"](env.observation))
        return act

    # name -> (policy factory, queue override): the override (Smaragdis and
    # Papageorgiou 2003; the engine's storage=True, S5) releases at least what
    # keeps each ramp's queue within its storage, whatever the policy asks
    return {"no control": (lambda: (lambda env: np.ones(len(env.levers))), False),
            "fixed meters 600 veh/h": (fixed(600.0), False), "fixed meters 450 veh/h": (fixed(450.0), False),
            "fixed meters 300 veh/h": (fixed(300.0), False), "ALINEA": (alinea, False),
            "fixed meters 600 veh/h + queue override": (fixed(600.0), True),
            "ALINEA + queue override": (alinea, True)}


def episode(env, policy, seed=None, options=None):
    env.reset(seed=seed, options=options)
    while True:
        _, _, term, trunc, info = env.step(policy(env))
        if term or trunc:
            return info["episode"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for variant in (None, "incident"):
        sc = spec.load(SCEN / "e1_corridor.json", variant)
        envs = {False: RippleEnv(sc), True: RippleEnv(sc, storage=True)}
        for name, (make, override) in baselines(envs[False], sc).items():
            env = envs[override]
            det = episode(env, make())
            noisy = [episode(env, make(), seed=s, options={"noise": NOISE}) for s in NOISE_SEEDS]
            score = [x["total_time_spent_veh_h"] + x["limit_delay_veh_h"] for x in noisy]
            rows.append({
                "scenario": "e1_corridor", "variant": variant or "normal", "controller": name,
                "kind": "baseline", "engine": "unsim-ltm-drop", "control_period_s": env.period,
                "queue_override": override,
                "deterministic": {"score_veh_h": det["total_time_spent_veh_h"] + det["limit_delay_veh_h"], **det},
                "noisy": {"seeds": NOISE_SEEDS, "noise": NOISE, "scores_veh_h": score, "score_mean_veh_h": float(np.mean(score)),
                          "score_sd_veh_h": float(np.std(score, ddof=1)),
                          "storage_excess_max_veh": float(max(x["storage_excess_veh"] for x in noisy))},
            })
            print(f"{variant or 'normal':9s} {name:40s} det {rows[-1]['deterministic']['score_veh_h']:8.1f}  "
                  f"noisy {np.mean(score):8.1f} ± {np.std(score, ddof=1):5.1f}  "
                  f"storage excess {rows[-1]['noisy']['storage_excess_max_veh']:.1f}", flush=True)
    board = {"format": FORMAT, "code_version": code_version(), "rows": rows}
    with open(OUT / "leaderboard.json", "w", newline="\n") as f:
        json.dump(board, f, indent=2)

    figure(rows)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
