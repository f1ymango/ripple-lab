"""R1: dynamic route choice in the UNsim engine, checked against known answers.

Phase 1, layer L0 ("Dynamic route choice from scenario files"). Scenarios
with ``behaviour.model = "dynamic_user_optimum"`` now run on UNsim's DUO
route choice. This experiment checks the engine against answers derived by
hand (ripple_lab.known_answers) with the tolerances declared in
docs/route-choice-r1.md before the first run:

* T1 two routes and one bottleneck: flow split and equilibrium queue, for both
  of UNsim's travel-time estimators;
* T2 Daganzo (1998) spillback: the alternative route is never used;
* T3 dynamic Braess: adding a bridge raises everyone's travel time, while
  with routes held fixed it changes nothing (instant vs adapted, as in E0);
* T4 consistency: Python stepped vs whole run, Python vs JAX.

Then how the route-update interval and logit routing change T1 and the
no-bridge Braess case.

Run from lab/:  python -m experiments.r1_route_choice   (about 1 minute)
Writes results/r1/ (JSON and figures).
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
OUT = LAB / "results" / "r1"
WIN = (90, 150)
T1, T3 = two_routes(), braess()


def load(name, variant=None, **behaviour):
    sc = spec.load(SCEN / name, variant)
    if behaviour:
        sc = copy.deepcopy(sc)
        sc["behaviour"].update(behaviour)
        spec.validate(sc)
    return sc


def run(sc):
    e = Engine(sc)
    return e, e.run()


def check(name, value, target, lo, hi):
    """lo/hi: relative bounds (e.g. -0.05, +0.05)."""
    ok = target * (1 + lo) - 1e-9 * target <= value <= target * (1 + hi) + 1e-9 * target
    return {"test": name, "value": value, "target": target, "range": [target * (1 + lo), target * (1 + hi)],
            "pass": bool(ok)}


def series(r, e, link, kind, every_s=60.0):
    """Per-period mean inflow (veh/h) or vehicles on a link."""
    n = int(round(every_s / e.dt))
    if kind == "inflow":
        i = e.index[e.pieces[link][0].name]
        c = r.arr[i, ::n]
        return np.diff(c) / every_s * 3600
    rows = [e.index[pc.name] for pc in e.pieces[link]]
    occ = r.occupancy[rows].sum(axis=0)
    return occ[: len(occ) // n * n].reshape(-1, n).mean(axis=1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    checks, record = [], {}

    # ---------------------------------------------------------------- T1
    t1 = {}
    for variant, method, rel in ((None, "avg_density", 0.15), ("multipoint", "multipoint", 0.20)):
        e, r = run(load("two_routes.json", variant))
        t1[method] = (e, r)
        checks.append(check(f"T1 {method}: route 2 flow (veh/h)", r.link_inflow_veh_h("a2", *WIN),
                            T1["route2_veh_h"], -0.05, 0.05))
        checks.append(check(f"T1 {method}: vehicles on a1", r.link_vehicles("a1", *WIN),
                            T1[method]["vehicles"], -rel, rel))
        record[f"t1_{method}"] = {"route2_veh_h": r.link_inflow_veh_h("a2", *WIN),
                                  "b1_discharge_veh_h": r.link_outflow_veh_h("b1", *WIN),
                                  "a1_vehicles": r.link_vehicles("a1", *WIN),
                                  "total_time_spent_veh_h": r.metrics["total_time_spent_veh_h"]}

    # ---------------------------------------------------------------- T2
    e2, r2 = run(load("daganzo_spillback.json"))
    k0, k1 = r2._window(*WIN)
    upstream = r2.occupancy[e2.index["in"]] + r2.origin_queue.sum(axis=0)
    growth = (upstream[k1 - 1] - upstream[k0]) / ((k1 - 1 - k0) * e2.dt) * 3600
    a2_total = float(r2.arr[e2.index["a2"], -1])
    checks.append({"test": "T2: vehicles entering route 2", "value": a2_total, "target": 0.0, "range": [0, 1],
                   "pass": a2_total < 1})
    checks.append(check("T2: b1 discharge (veh/h)", r2.link_outflow_veh_h("b1", *WIN), 1800.0, -0.01, 0.01))
    checks.append(check("T2: upstream queue growth (veh/h)", growth, 900.0, -0.05, 0.05))
    record["t2"] = {"route2_vehicles": a2_total, "b1_discharge_veh_h": r2.link_outflow_veh_h("b1", *WIN),
                    "upstream_growth_veh_h": growth}

    # ---------------------------------------------------------------- T3
    t3 = {}
    for v in (None, "multipoint", "fixed", "bridge", "bridge_multipoint", "bridge_fixed"):
        e, r = run(load("braess_dynamic.json", v))
        t3[v or "duo"] = {"mean_travel_time_s": r.mean_travel_time_s(*WIN),
                          "bridge_veh_h": r.link_inflow_veh_h("A-B", *WIN) if "A-B" in e.pieces else 0.0,
                          "total_time_spent_veh_h": r.metrics["total_time_spent_veh_h"]}
    for v, method, rel in (("bridge", "avg_density", 0.15), ("bridge_multipoint", "multipoint", 0.10)):
        checks.append(check(f"T3 {method}: bridge flow (veh/h)", t3[v]["bridge_veh_h"], T3["bridge_veh_h"], -0.1, 0.1))
        checks.append(check(f"T3 {method}: mean travel time with bridge (s)", t3[v]["mean_travel_time_s"],
                            T3[method]["mean_true_s"], -rel, rel))
    for v, label in (("duo", "avg_density"), ("multipoint", "multipoint"), ("fixed", "fixed routes")):
        checks.append(check(f"T3 {label}: mean travel time without bridge (s)", t3[v]["mean_travel_time_s"],
                            T3["no_bridge_s"], -0.01, 0.10))
    for a, b, label in (("duo", "bridge", "avg_density"), ("multipoint", "bridge_multipoint", "multipoint")):
        d = t3[b]["mean_travel_time_s"] - t3[a]["mean_travel_time_s"]
        checks.append({"test": f"T3 {label}: paradox sign (bridge minus none, s)", "value": d, "target": None,
                       "range": [0, None], "pass": d > 0})
    instant = t3["bridge_fixed"]["total_time_spent_veh_h"] - t3["fixed"]["total_time_spent_veh_h"]
    checks.append({"test": "T3: instant effect of the bridge (veh-h)", "value": instant, "target": 0.0,
                   "range": [0, 0], "pass": abs(instant) <= 1e-9 * t3["fixed"]["total_time_spent_veh_h"]})
    record["t3"] = t3

    # ---------------------------------------------------------------- T4
    e = Engine(load("braess_dynamic.json", "bridge"))
    W = e.world()
    e.advance(W, e.tsize)
    whole = np.array([lk.cum_arrival for lk in W.LINKS])
    py = e.run()
    jx = e.simulate_jax()
    stepped_diff = float(np.abs(whole - py.arr).max())
    rel = abs(py.metrics["total_time_spent_veh_h"] - jx.metrics["total_time_spent_veh_h"]) / py.metrics[
        "total_time_spent_veh_h"]
    checks.append({"test": "T4: stepped minus whole run (veh, max)", "value": stepped_diff, "target": 0.0,
                   "range": [0, 1e-9], "pass": stepped_diff <= 1e-9 * whole.max()})
    checks.append({"test": "T4: Python vs JAX total time spent (relative)", "value": rel, "target": 0.0,
                   "range": [0, 1e-6], "pass": rel <= 1e-6})
    record["t4"] = {"stepped_vs_whole_max_veh": stepped_diff, "python_vs_jax_relative": rel,
                    "python_s": py.seconds, "jax_s": jx.seconds}

    # ---------------------------------------------------------------- sensitivity
    sens = []
    settings = [{"update_interval_s": s} for s in (30, 60, 120, 300)] + \
               [{"update_interval_s": 60, "logit_temperature_s": T} for T in (15, 60, 240)]
    for b in settings:
        _, r_1 = run(load("two_routes.json", **b))
        _, r_3 = run(load("braess_dynamic.json", **b))
        _, r_3b = run(load("braess_dynamic.json", "bridge", **b))
        sens.append({**b, "t1_route2_veh_h": r_1.link_inflow_veh_h("a2", *WIN),
                     "t1_b1_discharge_veh_h": r_1.link_outflow_veh_h("b1", *WIN),
                     "t1_a1_vehicles": r_1.link_vehicles("a1", *WIN),
                     "t3_no_bridge_s": r_3.mean_travel_time_s(*WIN),
                     "t3_bridge_s": r_3b.mean_travel_time_s(*WIN)})
    record["sensitivity"] = sens

    for c in checks:
        print(f"{'PASS' if c['pass'] else 'MISS'}  {c['test']}: {c['value']:.4g}")

    _fig_t1_t2(t1, e2, r2)
    _fig_t3(t3)
    _fig_sensitivity(sens)

    out = {
        "experiment": "R1 dynamic route choice (UNsim DUO) against known answers",
        "unsim": unsim.__version__,
        "window_min": WIN,
        "known_answers": {"two_routes": T1, "braess": T3},
        "checks": checks,
        "results": record,
        "code_version": code_version(),
    }
    with open(OUT / "r1_route_choice.json", "w", newline="\n") as f:
        json.dump(out, f, indent=2, default=lambda o: o.item())
    print(f"wrote {OUT}")


def _fig_t1_t2(t1, e2, r2):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    colours = {"avg_density": "C0", "multipoint": "C1"}
    for method, (e, r) in t1.items():
        t = np.arange(len(series(r, e, "a2", "inflow"))) + 0.5
        ax[0].plot(t, series(r, e, "a2", "inflow"), color=colours[method], lw=0.9, label=method)
        ax[1].plot(np.arange(len(series(r, e, "a1", "veh"))) + 0.5, series(r, e, "a1", "veh"),
                   color=colours[method], lw=0.9, label=method)
        ax[1].axhline(T1[method]["vehicles"], color=colours[method], ls="--", lw=1)
    ax[0].axhline(T1["route2_veh_h"], color="k", ls="--", lw=1, label="known answer")
    ax[0].set(title="T1: flow entering route 2 (per minute)", xlabel="minute", ylabel="veh/h", xlim=(0, 160))
    ax[1].set(title="T1: vehicles on a1 (dashed: known answers)", xlabel="minute", ylabel="vehicles",
              xlim=(0, 160))
    ax[0].legend(fontsize=8)
    ax[1].legend(fontsize=8)
    mins = np.arange(r2.occupancy.shape[1]) * e2.dt / 60
    ax[2].plot(mins, r2.occupancy[e2.index["a1"]], label="on a1 (0.3 km)")
    ax[2].plot(mins, r2.occupancy[e2.index["in"]], label="on the entry link")
    ax[2].plot(mins, r2.origin_queue.sum(axis=0), label="waiting at the origin")
    ax[2].plot(mins, r2.occupancy[e2.index["a2"]], label="on route 2")
    ax[2].set(title="T2: Daganzo spillback, route 2 never used", xlabel="minute", ylabel="vehicles",
              xlim=(0, 200))
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_r1_two_routes.png", dpi=130)
    plt.close(fig)


def _fig_t3(t3):
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    cases = [("fixed routes", "fixed", "bridge_fixed", None),
             ("DUO avg_density", "duo", "bridge", "avg_density"),
             ("DUO multipoint", "multipoint", "bridge_multipoint", "multipoint")]
    x = np.arange(len(cases))
    no = [t3[a]["mean_travel_time_s"] for _, a, _, _ in cases]
    yes = [t3[b]["mean_travel_time_s"] for _, _, b, _ in cases]
    ax.bar(x - 0.2, no, 0.4, label="without bridge", color="C7")
    ax.bar(x + 0.2, yes, 0.4, label="with bridge", color="C3")
    for i, (_, _, _, m) in enumerate(cases):
        ax.plot([i - 0.4, i], [T3["no_bridge_s"]] * 2, "k--", lw=1)
        target = T3[m]["mean_true_s"] if m else T3["no_bridge_s"]
        ax.plot([i, i + 0.4], [target] * 2, "k--", lw=1)
    ax.axhline(T3["bridge_point_queue_s"], color="k", ls=":", lw=1, label="point-queue answer with bridge")
    ax.set_xticks(x, [c[0] for c in cases])
    ax.set(ylabel="mean travel time, minutes 90–150 (s)",
           title="T3 dynamic Braess: the bridge helps nobody once drivers re-route\n(dashed: known answers)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_r1_braess.png", dpi=130)
    plt.close(fig)


def _fig_sensitivity(sens):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    labels = [f"{s['update_interval_s']} s" + (f", logit {s['logit_temperature_s']} s"
                                                 if "logit_temperature_s" in s else "") for s in sens]
    x = np.arange(len(sens))
    ax[0].bar(x, [s["t1_route2_veh_h"] for s in sens], color="C0")
    ax[0].axhline(T1["route2_veh_h"], color="k", ls="--", lw=1)
    ax[0].set_xticks(x, labels, rotation=30, ha="right", fontsize=8)
    ax[0].set(title="T1: flow on route 2 (known answer 900)", ylabel="veh/h")
    ax[1].bar(x - 0.2, [s["t3_no_bridge_s"] for s in sens], 0.4, color="C7", label="without bridge")
    ax[1].bar(x + 0.2, [s["t3_bridge_s"] for s in sens], 0.4, color="C3", label="with bridge")
    ax[1].axhline(T3["no_bridge_s"], color="k", ls="--", lw=1)
    ax[1].set_xticks(x, labels, rotation=30, ha="right", fontsize=8)
    ax[1].set(title="T3: mean travel time (avg_density estimator)", ylabel="s")
    ax[1].legend(fontsize=8)
    fig.suptitle("Route-update interval and logit routing")
    fig.tight_layout()
    fig.savefig(OUT / "fig_r1_sensitivity.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
