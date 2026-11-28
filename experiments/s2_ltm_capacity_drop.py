"""S2: capacity drop in the link transmission model (UNsim engine).

S1 found that our CTM's capacity-drop rule, bolted onto UNsim's links, adds
about the right delay but leaves a ghost queue (docs/engine-spike-s1.md,
finding 5). S2 replaces it with the node rules of van der Gun, Pel and van
Arem (2017, TR-B 98:154, sections 4.5 and 6), implemented in
ripple_lab.engine_unsim.JaxModel.step, and asks:

1. Does it give the CTM's delays on the E1 corridor, without a ghost queue,
   with and without ALINEA?
2. Where it differs, why? Delay against cell size, for the CTM, the bolted-on
   rule and the new model.
3. Can gradient descent still find good metering plans once the drop is in
   the model?

Run from lab/:  python -m experiments.s2_ltm_capacity_drop
Writes results/s2/ (JSON, figures and a side-by-side playback page).
"""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import jax
import matplotlib.pyplot as plt
import unsim

from experiments.e1_metering import CORRIDOR, INCIDENT, make_alinea
from ripple_lab import scenario as spec
from ripple_lab.corridor import Result, simulate
from ripple_lab.engine_unsim import CorridorBridge, Engine, optimise
from ripple_lab.playback import write_playback
from ripple_lab.provenance import code_version

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / "results" / "s2"
SCENARIO = LAB / "scenarios" / "e1_corridor.json"
DT = 10.0  # s, as in E1 and S1
HORIZON_S = 6 * 3600.0
SCENARIOS = {"normal": None, "incident": "incident"}
GRID_DT = 4.0  # s: below the 4.5 s free-flow time of a 0.125 km cell
GRID_CELLS = (0.5, 0.25, 0.125)  # km
OPT_ITERATIONS = 300
OPT_STARTS = (0.99, 0.7)  # meter fraction everywhere at iteration 0
BOTTLENECK_CELL = 19  # last 3-lane cell before the lane drop
COLOURS = {"CTM": "#9aa5b1", "LTM + CTM rule": "#e0a458", "LTM + van der Gun": "#c8641e"}


def ctm_free_flow(cs: spec.CorridorScenario, dt: float) -> float:
    c = replace(cs.corridor, capacity_drop=0.0, lanes=tuple(10 * l for l in cs.corridor.lanes),
                on_ramps=tuple(replace(r, capacity=1e6) for r in cs.corridor.on_ramps))
    kw = dict(cs.simulate_kwargs, dt_s=dt)
    return simulate(c, cs.demand, **kw).metrics["total_time_spent_veh_h"]


def with_cells(raw: dict, cell: float) -> dict:
    """The E1 scenario on another cell length. Speed-limit levers are dropped
    and meter measures shortened to one cell, so the corridor converter
    accepts it (only uncontrolled runs use it)."""
    r = copy.deepcopy(raw)
    r["physics"]["cell_length"] = cell
    r["levers"] = [l for l in r["levers"] if l["type"] == "ramp_meter"]
    for lever in r["levers"]:
        for m in lever.get("measure", []):
            m["end_lr"] = m["start_lr"] + 1000 * cell
    return r


def tts(x) -> float:
    return x.metrics["total_time_spent_veh_h"]


def flow_series(r: Result, cell: int, minutes: float = 1.0) -> np.ndarray:
    n = int(round(60 * minutes / r.dt_s))
    x = r.outflow[:, cell]
    return x[: len(x) // n * n].reshape(-1, n).mean(1)


def plot_time_space(path: Path, rows: dict) -> None:
    """rows: label -> (CTM Result, LTM Result, dropped flags (steps, cells))."""
    fig, axes = plt.subplots(len(rows), 3, figsize=(15, 3.4 * len(rows)), dpi=130, squeeze=False)
    lanes = np.array(CORRIDOR.lanes, float)
    for row, (label, (a, b, flags)) in enumerate(rows.items()):
        n = min(len(a.t_s), len(b.t_s))
        ext = (0, CORRIDOR.n_cells * CORRIDOR.cell_km, n * DT / 60, 0)
        for col, (data, name) in enumerate(((a.density[:n] / lanes, "our CTM"),
                                            (b.density[:n] / lanes, "LTM + van der Gun drop"))):
            ax = axes[row, col]
            im = ax.imshow(data, aspect="auto", extent=ext, cmap="magma_r", vmin=0, vmax=120)
            ax.set_title(f"{label}: {name}", fontsize=9)
            ax.set_xlabel("km")
            ax.set_ylabel("minute")
            fig.colorbar(im, ax=ax, label="veh/km/lane")
        ax = axes[row, 2]
        ax.imshow(flags[:n], aspect="auto", extent=ext, cmap="Oranges", vmin=0, vmax=1.4)
        ax.set_title(f"{label}: pieces limited to their discharge rate (LTM)", fontsize=9)
        ax.set_xlabel("km")
        ax.set_ylabel("minute")
    fig.suptitle("S2: density with a 10% capacity drop, no control", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_bottleneck(path: Path, ctm: Result, ltm: Result) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=130)
    for r, name in ((ctm, "CTM"), (ltm, "LTM + van der Gun")):
        f = flow_series(r, BOTTLENECK_CELL)
        ax.plot(np.arange(len(f)), f, color=COLOURS[name], label=name, lw=1.6)
    for y, text in ((4000, "capacity 4,000"), (3600, "discharge rate 3,600")):
        ax.axhline(y, color="0.6", ls=":", lw=1)
        ax.text(285, y + 20, text, fontsize=7, color="0.4", ha="right")
    ax.set_xlim(0, 290)
    ax.set_ylim(2500, 4200)
    ax.set_xlabel("minute")
    ax.set_ylabel("flow into the lane drop, veh/h (1-min mean)")
    ax.set_title("Normal peak, no control: the LTM breaks down as soon as demand exceeds capacity; "
                 "the CTM waits for a cell to fill", fontsize=9)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_grid(path: Path, grid: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=130)
    for ax, scenario in zip(axes, SCENARIOS):
        for name, marker in (("CTM", "s"), ("LTM + CTM rule", "^"), ("LTM + van der Gun", "o")):
            y = [grid[scenario][str(c)][name] for c in GRID_CELLS]
            ax.plot(GRID_CELLS, y, marker=marker, color=COLOURS[name], label=name)
            for c, v in zip(GRID_CELLS, y):
                ax.annotate(f"{v:,.0f}", (c, v), textcoords="offset points", xytext=(4, 4), fontsize=7)
        ax.set_xscale("log", base=2)
        ax.set_xticks(GRID_CELLS, [f"{c:g}" for c in GRID_CELLS])
        ax.invert_xaxis()
        ax.set_xlabel("cell / piece length, km (finer to the right)")
        ax.set_ylabel("delay, vehicle-hours")
        ax.set_title(f"{scenario} peak, no control, dt {GRID_DT:g} s", fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle("S2: delay against discretisation", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_optimisation(path: Path, opt: dict, reference: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), dpi=130)
    for ax, scenario in zip(axes, SCENARIOS):
        for start, ls in zip(OPT_STARTS, ("-", "--")):
            ax.plot(opt[scenario][str(start)]["history"], color="#c8641e", ls=ls, lw=1,
                    label=f"descent from fraction {start:g}")
        ref = reference[scenario]
        for key, colour, text in (("no_control", "0.3", "no control"), ("alinea", "#7f3c8d", "ALINEA"),
                                  ("no_drop_plan", "#2a7ab9", "no-drop optimum, run with drop"),
                                  ("no_drop_bound", "#2a7ab9", "no-drop optimum (a lower bound)")):
            ax.axhline(ref[key], color=colour, ls=":" if key == "no_drop_bound" else "-.", lw=1,
                       label=f"{text}: {ref[key]:,.0f}")
        ax.set_xlabel("iteration")
        ax.set_ylabel("delay, vehicle-hours")
        ax.set_title(f"{scenario} peak: metering by gradient descent, 10% drop in the model", fontsize=9)
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = json.loads(SCENARIO.read_text())

    # 1. the three models on E1 (dt 10 s, 0.5 km), with and without ALINEA
    table, runs, flags, timing, reference, engines = [], {s: {} for s in SCENARIOS}, {}, {}, {}, {}
    for scenario, variant in SCENARIOS.items():
        sc = spec.from_dict(raw, variant)
        cs = spec.to_corridor(sc)
        engine = Engine(sc, dt_s=DT, horizon_s=HORIZON_S)
        engines[scenario] = engine
        bridge = CorridorBridge(engine, cs)
        ff_ctm, ff_ltm = ctm_free_flow(cs, DT), tts(engine.free_flow().run())
        print(f"{scenario}: free-flow time CTM {ff_ctm:,.2f}, LTM {ff_ltm:,.2f} veh-h")
        reference[scenario] = {"free_flow_ltm": ff_ltm}
        for case, ctl in (("no control", None), ("ALINEA", make_alinea)):
            ctm = simulate(cs.corridor, cs.demand, ctl() if ctl else None, cs.incidents, **cs.simulate_kwargs)
            bolt = engine.run(bridge.controller(ctl()) if ctl else None, drop="ctm")
            vdg = engine.run(bridge.controller(ctl()) if ctl else None, drop="ltm")
            timing[f"{scenario}_{case}_ltm_s"] = vdg.seconds
            if ctl is None:
                flags[scenario] = vdg.dropped[[engine.index[p] for p in bridge.cell_piece]].T
            res = {"CTM": ctm, "LTM + CTM rule": bridge.result(bolt), "LTM + van der Gun": bridge.result(vdg)}
            for name, r in res.items():
                runs[scenario][f"{name}: {case}"] = r
            row = {"scenario": scenario, "case": case, "CTM": tts(ctm) - ff_ctm,
                   "LTM + CTM rule": tts(bolt) - ff_ltm, "LTM + van der Gun": tts(vdg) - ff_ltm}
            lanes = np.array(CORRIDOR.lanes, float)
            row["peak density after lane drop"] = {
                name: float((r.density[:, BOTTLENECK_CELL + 1] / lanes[BOTTLENECK_CELL + 1]).max())
                for name, r in res.items()}
            table.append(row)
            print(f"  {case:10s} CTM {row['CTM']:8,.1f}  LTM+CTM rule {row['LTM + CTM rule']:8,.1f}  "
                  f"LTM+vdG {row['LTM + van der Gun']:8,.1f}  (peak k after lane drop "
                  + ", ".join(f"{v:.0f}" for v in row["peak density after lane drop"].values()) + ")")
            key = "no_control" if ctl is None else "alinea"
            reference[scenario][key] = row["LTM + van der Gun"]

    # 2. delay against cell size (no control)
    grid = {s: {} for s in SCENARIOS}
    for scenario, variant in SCENARIOS.items():
        for cell in GRID_CELLS:
            sc = spec.from_dict(with_cells(raw, cell), variant)
            cs = spec.to_corridor(sc)
            engine = Engine(sc, dt_s=GRID_DT, horizon_s=HORIZON_S)
            ff_ltm = tts(engine.free_flow().run())
            ctm = tts(simulate(cs.corridor, cs.demand, None, cs.incidents, **dict(cs.simulate_kwargs, dt_s=GRID_DT)))
            grid[scenario][str(cell)] = {"CTM": ctm - ctm_free_flow(cs, GRID_DT),
                                         "LTM + CTM rule": tts(engine.run(drop="ctm")) - ff_ltm,
                                         "LTM + van der Gun": tts(engine.run(drop="ltm")) - ff_ltm}
            print(f"  grid {scenario} {cell:5.3f} km: " +
                  "  ".join(f"{k} {v:,.1f}" for k, v in grid[scenario][str(cell)].items()))

    # 3. metering by gradient descent with the drop in the model
    opt = {s: {} for s in SCENARIOS}
    for scenario, engine in engines.items():
        ff = reference[scenario]["free_flow_ltm"]
        plain, dropped = engine.jax("fraction"), engine.jax("fraction", drop=True)
        x0, b0, _, _ = optimise(plain, OPT_ITERATIONS)
        reference[scenario]["no_drop_bound"] = b0 - ff
        reference[scenario]["no_drop_plan"] = float(dropped.loss(x0)) - ff
        for start in OPT_STARTS:
            plan, best, history, seconds = optimise(dropped, OPT_ITERATIONS, start=start)
            h = np.array(history) - ff
            opt[scenario][str(start)] = {
                "best": best - ff, "best_iteration": int(np.argmin(h)), "final": float(h[-1]),
                "median_last_100": float(np.median(h[-100:])), "seconds": seconds, "history": h.tolist(),
                "released": dropped.released(plan).round(1).tolist()}
            print(f"  {scenario} descent from {start}: best {best - ff:,.1f} (iteration {int(np.argmin(h))}), "
                  f"median of last 100 {np.median(h[-100:]):,.1f}, {seconds:.0f} s")
        print(f"  {scenario}: no-drop optimum {b0 - ff:,.1f}; the same plan with the drop "
              f"{reference[scenario]['no_drop_plan']:,.1f}")

    plot_time_space(OUT / "fig_s2_time_space.png",
                    {f"{s} peak": (runs[s]["CTM: no control"], runs[s]["LTM + van der Gun: no control"], flags[s])
                     for s in SCENARIOS})
    plot_bottleneck(OUT / "fig_s2_bottleneck.png", runs["normal"]["CTM: no control"],
                    runs["normal"]["LTM + van der Gun: no control"])
    plot_grid(OUT / "fig_s2_grid.png", grid)
    plot_optimisation(OUT / "fig_s2_optimisation.png", opt, reference)
    write_playback(
        OUT / "s2_playback.html",
        title="S2 playback: 10% capacity drop in our CTM and in the LTM (van der Gun et al., 2017)",
        corridor=CORRIDOR,
        runs={s: {k: runs[s][k] for k in ("CTM: no control", "LTM + van der Gun: no control",
                                          "CTM: ALINEA", "LTM + van der Gun: ALINEA")}
              for s in SCENARIOS},
        scenario_labels={"normal": "Normal peak", "incident": "Peak with incident (km 4.5, min 45-75)"},
        incidents={"incident": [INCIDENT]},
        free_flow_veh_h=reference["normal"]["free_flow_ltm"],
    )

    record = {
        "experiment": "S2",
        "question": "Does a capacity drop after van der Gun et al. (2017) in the LTM reproduce the CTM's "
                    "delays without a ghost queue, and does gradient metering still work with it?",
        "engine": {"name": "UNsim", "version": getattr(unsim, "__version__", "0.16.0"), "jax": jax.__version__,
                   "adapter": "ripple_lab/engine_unsim.py (JaxModel.step)"},
        "method": "van der Gun, Pel and van Arem (2017), TR-B 98:154, sections 4.5 and 6: onset when a link "
                  "cannot send its demand at its downstream node (accelerating discharge rate from that "
                  "step, step recomputed); overloaded outgoing links accept at most their merging discharge "
                  "rate; release when the link's exit queue has drained. Triangular link model kept.",
        "capacity_drop": CORRIDOR.capacity_drop,
        "scenario": "scenarios/e1_corridor.json",
        "delay_veh_h": table,
        "grid": {"dt_s": GRID_DT, "delay_veh_h": grid},
        "metering_with_drop": {"iterations": OPT_ITERATIONS, "reference_delay_veh_h": reference,
                               "descent": {s: {k: {kk: vv for kk, vv in v.items() if kk != "history"}
                                               | {"history_every_25": v["history"][::25]}
                                               for k, v in o.items()} for s, o in opt.items()}},
        "timing_s": timing,
        "code_version": code_version(),
    }
    with open(OUT / "s2_ltm_capacity_drop.json", "w", newline="\n") as f:
        json.dump(record, f, indent=2)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
