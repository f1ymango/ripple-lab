"""R2: dynamic route choice with the capacity drop, checked against known answers.

Phase 1, layer L0 (second half of "Dynamic route choice from scenario
files"). The capacity drop of S2 (van der Gun et al., 2017) now runs with
UNsim's DUO route choice, in JaxModel._duo_step. This experiment checks the
declared answers of docs/route-choice-r2.md (K1-K5) and then asks how the
drop and hard route switching interact.

Run from lab/:  python -m experiments.r2_route_choice_drop   (about 5 minutes)
Writes results/r2/ (JSON and figures).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import unsim

from ripple_lab import scenario as spec
from ripple_lab.engine_unsim import Engine
from ripple_lab.known_answers import braess, two_routes
from ripple_lab.provenance import code_version

LAB = Path(__file__).resolve().parents[1]
SCEN = LAB / "scenarios"
OUT = LAB / "results" / "r2"
WIN = (90, 150)
DROP = 0.1
C = (1 - DROP) * 1800
K3, K4 = two_routes(c1=C), braess(c=C)
R1_T1, R1_T3 = two_routes(), braess()


def engine(name, variant=None, drop=DROP, **behaviour):
    sc = copy.deepcopy(spec.load(SCEN / name, variant))
    sc.setdefault("physics", {})["capacity_drop"] = drop
    sc["behaviour"].update(behaviour)
    spec.validate(sc)
    return Engine(sc)


def check(name, value, target, rel):
    ok = abs(value - target) <= rel * abs(target) * (1 + 1e-9) if target else abs(value) <= rel
    return {"test": name, "value": float(value), "target": target, "tolerance": rel, "pass": bool(ok)}


def queue_empty_share(r, e, link, flow):
    """Share of the window with no queue at the link's exit: vehicles on the
    link at most what free flow at ``flow`` holds (+1)."""
    k0, k1 = r._window(*WIN)
    pc = e.pieces[link]
    free = sum(p.length_km for p in pc) * flow / pc[0].free_speed
    occ = r.occupancy[[e.index[p.name] for p in pc], k0:k1].sum(axis=0)
    return float((occ <= free + 1).mean())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    checks, rec = [], {}

    # K1 reduction
    for name, variant in (("two_routes.json", None), ("braess_dynamic.json", "bridge")):
        e = engine(name, variant, drop=0.0)
        a = e.run(drop="ltm").metrics["total_time_spent_veh_h"]
        b = e.simulate_jax().metrics["total_time_spent_veh_h"]
        checks.append(check(f"K1 {name} {variant or ''}: drop 0 vs UNsim DUO (relative)", abs(a - b) / b, 0, 1e-12))

    # K3 two routes, with and without the drop
    k3 = {}
    for variant, method in ((None, "avg_density"), ("multipoint", "multipoint")):
        for d in (0.0, DROP):
            e = engine("two_routes.json", variant, drop=d)
            r = e.run(drop="ltm")
            k3[(method, d)] = (e, r)
        e, r = k3[(method, DROP)]
        rel = 0.15 if method == "avg_density" else 0.20
        checks += [check(f"K3 {method}: b1 discharge (veh/h)", r.link_outflow_veh_h("b1", *WIN), C, 0.01),
                   check(f"K3 {method}: route 2 flow (veh/h)", r.link_inflow_veh_h("a2", *WIN), K3["route2_veh_h"], 0.05),
                   check(f"K3 {method}: vehicles on a1", r.link_vehicles("a1", *WIN), K3[method]["vehicles"], rel)]
    rec["k3"] = {f"{m}, drop {d}": {"b1_discharge_veh_h": r.link_outflow_veh_h("b1", *WIN),
                                     "route2_veh_h": r.link_inflow_veh_h("a2", *WIN),
                                     "a1_vehicles": r.link_vehicles("a1", *WIN),
                                     "a1_queue_empty_share": queue_empty_share(r, e, "a1", r.link_inflow_veh_h("a1", *WIN)),
                                     "total_time_spent_veh_h": r.metrics["total_time_spent_veh_h"]}
                 for (m, d), (e, r) in k3.items()}

    # K4 Braess
    k4 = {}
    cases = {"fixed": ("fixed", {}), "fixed+bridge": ("bridge_fixed", {}),
             "avg_density": (None, {}), "avg_density+bridge": ("bridge", {}),
             "multipoint": ("multipoint", {}), "multipoint+bridge": ("bridge_multipoint", {}),
             "logit 60 s": (None, {"logit_temperature_s": 60}), "logit 60 s+bridge": ("bridge", {"logit_temperature_s": 60})}
    for label, (variant, b) in cases.items():
        for d in (0.0, DROP):
            e = engine("braess_dynamic.json", variant, drop=d, **b)
            r = e.run(drop="ltm")
            k0, k1 = r._window(*WIN)
            bott = [e.index[x] for x in ("S-A1", "B-B1", "A1-A", "B1-E", "S-B", "A-B") if x in e.index]
            k4[(label, d)] = {"mean_travel_time_s": r.mean_travel_time_s(*WIN),
                              "bridge_veh_h": r.link_inflow_veh_h("A-B", *WIN) if "A-B" in e.pieces else 0.0,
                              "total_time_spent_veh_h": r.metrics["total_time_spent_veh_h"],
                              "dropped_share": {e.piece_of[e.all_pieces[0].name].link_id if False else lk:
                                                float(r.dropped[e.index[lk], k0:k1].mean())
                                                for lk in e.pieces if r.dropped is not None}}
    for label, method, rel in (("avg_density+bridge", "avg_density", 0.15), ("multipoint+bridge", "multipoint", 0.10)):
        v = k4[(label, DROP)]
        checks += [check(f"K4 {method}: bridge flow (veh/h)", v["bridge_veh_h"], K4["bridge_veh_h"], 0.10),
                   check(f"K4 {method}: travel time with bridge (s)", v["mean_travel_time_s"],
                         K4[method]["mean_true_s"], rel)]
    checks.append(check("K4 logit: travel time without bridge (s)", k4[("logit 60 s", DROP)]["mean_travel_time_s"],
                        K4["no_bridge_s"], 0.01))
    rec["k4"] = {f"{label}, drop {d}": v for (label, d), v in k4.items()}

    for c in checks:
        print(f"{'PASS' if c['pass'] else 'MISS'}  {c['test']}: {c['value']:.4g}")

    _fig_two_routes(k3)
    _fig_braess(k4)
    with open(OUT / "r2_route_choice_drop.json", "w", newline="\n") as f:
        json.dump({"experiment": "R2 dynamic route choice with the capacity drop", "unsim": unsim.__version__,
                   "drop": DROP, "window_min": WIN, "known_answers": {"two_routes": K3, "braess": K4},
                   "checks": checks, "results": rec, "code_version": code_version()},
                  f, indent=2, default=lambda o: o.item())
    print(f"wrote {OUT}")


def _per_minute(r, e, link, kind):
    n = int(round(60 / e.dt))
    if kind == "out":
        i = e.index[e.pieces[link][-1].name]
        return np.diff(r.dep[i, ::n]) * 60
    rows = [e.index[p.name] for p in e.pieces[link]]
    occ = r.occupancy[rows].sum(axis=0)
    return occ[: len(occ) // n * n].reshape(-1, n).mean(axis=1)


def _fig_two_routes(k3):
    fig, ax = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
    for col, method in enumerate(("avg_density", "multipoint")):
        for d, colour in ((0.0, "C7"), (DROP, "C3")):
            e, r = k3[(method, d)]
            out = _per_minute(r, e, "b1", "out")
            veh = _per_minute(r, e, "a1", "veh")
            ax[0, col].plot(np.arange(len(out)) + 0.5, out, color=colour, lw=0.9, label=f"drop {d:.0%}")
            ax[1, col].plot(np.arange(len(veh)) + 0.5, veh, color=colour, lw=0.9, label=f"drop {d:.0%}")
        ax[0, col].axhline(1800, color="C7", ls="--", lw=1)
        ax[0, col].axhline(C, color="C3", ls="--", lw=1)
        ax[1, col].axhline(R1_T1[method]["vehicles"], color="C7", ls="--", lw=1)
        ax[1, col].axhline(K3[method]["vehicles"], color="C3", ls="--", lw=1)
        ax[0, col].set(title=f"{method}: bottleneck b1 discharge (per minute)", ylabel="veh/h", ylim=(0, 2000))
        ax[1, col].set(title=f"{method}: vehicles on a1", xlabel="minute", ylabel="vehicles", xlim=(0, 160))
        ax[0, col].legend(fontsize=8, loc="lower center")
    fig.suptitle("K3 two routes: the drop lowers the bottleneck to 1,620 and pushes 180 veh/h onto route 2"
                 " (dashed: known answers)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_r2_two_routes.png", dpi=130)
    plt.close(fig)


def _fig_braess(k4):
    fig, ax = plt.subplots(figsize=(11, 4.8))
    groups = ["fixed", "avg_density", "multipoint", "logit 60 s"]
    x = np.arange(len(groups))
    bars = [("no bridge, no drop", "", 0.0, "#bbbbbb"), ("no bridge, drop", "", DROP, "#777777"),
            ("bridge, no drop", "+bridge", 0.0, "#f4a582"), ("bridge, drop", "+bridge", DROP, "#b2182b")]
    for j, (lab, suffix, d, colour) in enumerate(bars):
        ax.bar(x + (j - 1.5) * 0.2, [k4[(g + suffix, d)]["mean_travel_time_s"] for g in groups], 0.2,
               label=lab, color=colour)
    ax.axhline(K4["no_bridge_s"], color="k", ls="--", lw=1, label="known answer without bridge (342 s)")
    ax.axhline(K4["bridge_point_queue_s"], color="k", ls=":", lw=1, label="point queue with bridge (450 s)")
    ax.set_xticks(x, ["fixed routes", "DUO avg_density", "DUO multipoint", "DUO logit 60 s"])
    ax.set(ylabel="mean travel time, minutes 90–150 (s)",
           title="K4 dynamic Braess with a 10% capacity drop")
    ax.legend(fontsize=8, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_r2_braess.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
