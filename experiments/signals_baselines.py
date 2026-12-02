"""Signals and reference baselines: literature directions D1-D9.

Phase 1, L0, checklist rows "Signals" and "Reference controllers". Plan,
known answers and directions (declared before any run):
docs/signals-literature-and-plan.md section 5.

* Part A: Kouvelas-type 2x2 grid (D1-D5), demand D1 then D2 and the reverse.
* Part B: isolated junction, actuated vs fixed-time across v/c (D8, D9).
* Part C: congested 3x3 city grid at moderate and high demand (D6, D7),
  plus post-hoc sensitivities that do not change the declared verdicts.

Deterministic demand and 10 seeds of S4's demand noise. Python path of the
UNsim engine (no capacity drop: every junction is signalised and signal
approaches are exempt from it). One process, about an hour.

Run from lab/:
    python -m experiments.signals_baselines
Writes results/signals/.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ripple_lab.closed_loop import demand_factors
from ripple_lab.engine_unsim import Engine
from ripple_lab.provenance import code_version
from ripple_lab.signal_scenarios import D1, D2, city_grid, isolated, kouvelas_grid, kouvelas_plan
from ripple_lab.signals import (Actuated, FixedTime, MaxPressure, degree_of_saturation, growth_ratio,
                                static_link_flows, stability, webster_plan)

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / "results" / "signals"
SEEDS = list(range(10))
NOISE = {"level_sd": 0.05, "block_sd": 0.05, "block_s": 600.0, "phi": 0.8}  # S4
DT = 1.0
CITY_CYCLE = 90.0
CITY_X = 0.85  # moderate: Webster degree of saturation of the busiest junction on the mean flows
CITY_HIGH = 1.3  # high: demand x 1.3


def realisation(e: Engine, seed):
    return e if seed is None else e.with_demand(demand_factors(e, np.random.default_rng(seed), **NOISE))


def in_system(r) -> np.ndarray:
    return r.occupancy.sum(axis=0) + r.origin_queue.sum(axis=0)


def window_veh_h(r, t0_min, t1_min) -> float:
    k0, k1 = int(round(60 * t0_min / DT)), int(round(60 * t1_min / DT))
    return float(in_system(r)[k0:k1].sum() * DT / 3600)


def entry_veh_h(e: Engine, t0_min, t1_min) -> float:
    k0, k1 = int(round(60 * t0_min / DT)), int(round(60 * t1_min / DT))
    return float(sum(rate[k0:k1].mean() for _, _, rate in e.origins) * 3600)


def full_link_steps(e: Engine, r, links) -> int:
    """Link-steps with the link at 95% or more of its storage (spillback)."""
    return int(sum((r.occupancy[[e.index[pc.name] for pc in e.pieces[l]]].sum(axis=0)
                    >= 0.95 * e.link_storage[l]).sum() for l in links))


# --------------------------------------------------------------------------- part A
def part_a() -> dict:
    orders = {"D1-D2": (D1, D2), "D2-D1": (D2, D1)}
    out = {"orders": {}, "series": {}}
    for oname, (first, second) in orders.items():
        base = Engine(kouvelas_grid(first, second), dt_s=DT, horizon_s=3 * 3600)
        ctrls = {
            "FT1": lambda e: FixedTime(e, kouvelas_plan(D1)),
            "FT2": lambda e: FixedTime(e, kouvelas_plan(D2)),
            "MP1": lambda e: MaxPressure(e, "switch", interval_s=31.0, cycle_s=62.0),
            "MP2": lambda e: MaxPressure(e, "split", cycle_s=62.0),
            "ACT": lambda e: Actuated(e, {j: 35.0 for j in e.signals}),
        }
        rows = {}
        for cname, make in ctrls.items():
            rows[cname] = []
            for seed in [None] + SEEDS:
                e = realisation(base, seed)
                r = e.run(make(e), control_period_s=DT)
                g = [growth_ratio(r, 30, 60, entry_veh_h(e, 30, 60)), growth_ratio(r, 90, 120, entry_veh_h(e, 90, 120))]
                rows[cname].append({"seed": seed, "tts_veh_h": r.metrics["total_time_spent_veh_h"],
                                    "hour_veh_h": [window_veh_h(r, 0, 60), window_veh_h(r, 60, 120)],
                                    "growth": g, "verdict": [stability(x) for x in g],
                                    "left": r.metrics["vehicles_left_at_horizon"]})
                if seed is None:
                    out["series"][f"{oname}/{cname}"] = in_system(r)[::30].tolist()
            print(f"A {oname} {cname}: det TTS {rows[cname][0]['tts_veh_h']:.1f} {rows[cname][0]['verdict']}", flush=True)
        out["orders"][oname] = rows
    return out


def judge_a(a: dict) -> dict:
    def stable_count(rows, hour, want):
        det = rows[0]["verdict"][hour] == want
        n = sum(x["verdict"][hour] == want for x in rows[1:])
        return det, n

    o = a["orders"]
    v = {}
    # D1: matched plans in the first hour
    d1 = [stable_count(o["D1-D2"]["FT1"], 0, "stable"), stable_count(o["D2-D1"]["FT2"], 0, "stable")]
    v["D1"] = {"cases": d1, "pass": all(det and n >= 9 for det, n in d1)}
    # D2: mismatched plans (FT1 on D2, FT2 on D1), both hours where they occur
    d2 = [stable_count(o["D1-D2"]["FT1"], 1, "unstable"), stable_count(o["D2-D1"]["FT1"], 0, "unstable"),
          stable_count(o["D1-D2"]["FT2"], 0, "unstable"), stable_count(o["D2-D1"]["FT2"], 1, "unstable")]
    v["D2"] = {"cases": d2, "pass": all(det and n >= 9 for det, n in d2)}
    # D3: MP stable in every hour, both orders
    d3 = {f"{oname}/{c}/h{h + 1}": stable_count(o[oname][c], h, "stable")
          for oname in o for c in ("MP1", "MP2") for h in (0, 1)}
    v["D3"] = {"cases": d3, "pass": all(det and n >= 9 for det, n in d3.values())}
    # D4: MP below each fixed-time run (each is mismatched for one hour), every seed
    d4 = {}
    for oname in o:
        for mp in ("MP1", "MP2"):
            for ft in ("FT1", "FT2"):
                d4[f"{oname}/{mp}<{ft}"] = all(m["tts_veh_h"] < f["tts_veh_h"]
                                               for m, f in zip(o[oname][mp], o[oname][ft]))
    v["D4"] = {"cases": d4, "pass": all(d4.values())}
    # D5: MP1 <= MP2 in >= 8 of 10 seeds per order
    d5 = {}
    for oname in o:
        pairs = list(zip(o[oname]["MP1"], o[oname]["MP2"]))
        d5[oname] = {"deterministic": pairs[0][0]["tts_veh_h"] <= pairs[0][1]["tts_veh_h"],
                     "seeds": sum(m["tts_veh_h"] <= p["tts_veh_h"] for m, p in pairs[1:])}
    v["D5"] = {"cases": d5, "pass": all(c["seeds"] >= 8 for c in d5.values())}
    # reported: matched FT vs MP in the first hour
    v["reported_matched_hour1_veh_h"] = {
        oname: {c: float(np.mean([x["hour_veh_h"][0] for x in o[oname][c][1:]])) for c in o[oname]} for oname in o}
    return v


# --------------------------------------------------------------------------- part B
def part_b() -> dict:
    g, ig = 30.0, 5.0
    cycle = 2 * g + 2 * ig
    cap = 1800.0 * g / cycle
    ratios = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1]
    rows = []
    for x in ratios:
        v = x * cap
        e = Engine(isolated(v, v, minutes=60), dt_s=DT, horizon_s=90 * 60)
        res = {"v_over_c": x, "v_veh_h": v}
        for name, ctrl in (("FT", FixedTime(e, {"J": [g, g]})), ("ACT", Actuated(e, {"J": g}))):
            r = e.run(ctrl, control_period_s=DT)
            k0, k1 = 600, 3000  # minutes 10-50
            area = veh = 0.0
            for l in ("a", "c"):
                i, tau = e.index[l], int(round(e.tau[l]))
                xq = r.arr[i, k0 - tau:k1 - tau + 1] - r.dep[i, k0:k1 + 1]
                area += float(np.trapezoid(xq, dx=DT))
                veh += float(r.dep[i, k1] - r.dep[i, k0])
            res[name] = area / veh
        res["webster_uniform_s"] = cycle / 2 * (1 - g / cycle) ** 2 / (1 - v / 1800.0) if x < 1 else None
        rows.append(res)
        print(f"B v/c {x}: FT {res['FT']:.2f} s, ACT {res['ACT']:.2f} s", flush=True)
    d8 = {r["v_over_c"]: r["ACT"] < r["FT"] for r in rows if r["v_over_c"] <= 0.5}
    d9 = {r["v_over_c"]: abs(r["ACT"] - r["FT"]) <= 0.05 * r["FT"] for r in rows if r["v_over_c"] >= 0.95}
    return {"green_s": g, "intergreen_s": ig, "cycle_s": cycle, "capacity_veh_h": cap, "rows": rows,
            "D8": {"cases": d8, "pass": all(d8.values())}, "D9": {"cases": d9, "pass": all(d9.values())}}


# --------------------------------------------------------------------------- part C
def city_levels() -> dict[str, float]:
    e = Engine(city_grid(100.0), dt_s=DT)
    X = degree_of_saturation(e, static_link_flows(e, 0, 80), CITY_CYCLE)
    base = 100.0 * CITY_X / max(X.values())
    return {"moderate": base, "high": CITY_HIGH * base}


def part_c() -> dict:
    out = {"levels": {}, "series": {}, "sensitivity": {}}
    for level, B in city_levels().items():
        base = Engine(city_grid(B), dt_s=DT, horizon_s=(80 + 60) * 60)
        plan = webster_plan(base, static_link_flows(base, 0, 80), CITY_CYCLE)
        internal = [l for l in base.road_links if l.startswith("J")]
        ctrls = {
            "FT": lambda e: FixedTime(e, plan),
            "MP1": lambda e: MaxPressure(e, "switch", interval_s=CITY_CYCLE / 2, cycle_s=CITY_CYCLE),
            "MP2": lambda e: MaxPressure(e, "split", cycle_s=CITY_CYCLE),
            "ACT": lambda e: Actuated(e, {lv: list(g) for lv, g in plan.items()}),
        }
        rows = {}
        for cname, make in ctrls.items():
            rows[cname] = []
            for seed in [None] + SEEDS:
                e = realisation(base, seed)
                r = e.run(make(e), control_period_s=DT)
                rows[cname].append({"seed": seed, "tts_veh_h": r.metrics["total_time_spent_veh_h"],
                                    "left": r.metrics["vehicles_left_at_horizon"],
                                    "full_internal_link_steps": full_link_steps(e, r, internal),
                                    "full_entry_link_steps": full_link_steps(
                                        e, r, [l for l in e.road_links if l.startswith("in")])})
                if seed is None:
                    out["series"][f"{level}/{cname}"] = in_system(r)[::30].tolist()
            print(f"C {level} {cname}: det TTS {rows[cname][0]['tts_veh_h']:.1f}", flush=True)
        out["levels"][level] = {"base_veh_h": B, "plan": plan, "rows": rows}
        # post hoc, deterministic only, not part of the declared verdicts
        sens = {}
        for label, make in {
            "MP1 interval 10 s": lambda e: MaxPressure(e, "switch", interval_s=10.0),
            "MP1 interval 20 s": lambda e: MaxPressure(e, "switch", interval_s=20.0),
            "MP1 interval 45 s, unnormalised": lambda e: MaxPressure(e, "switch", interval_s=45.0, normalised=False),
            "MP1 interval 45 s, origin queues counted": lambda e: MaxPressure(e, "switch", interval_s=45.0,
                                                                              origin_queues=True),
            "FT cycle 60 s (Webster split)": lambda e: FixedTime(e, webster_plan(e, static_link_flows(e, 0, 80), 60.0)),
            "FT cycle 120 s (Webster split)": lambda e: FixedTime(e, webster_plan(e, static_link_flows(e, 0, 80), 120.0)),
        }.items():
            r = base.run(make(base), control_period_s=DT)
            sens[label] = r.metrics["total_time_spent_veh_h"]
            print(f"C {level} sensitivity {label}: {sens[label]:.1f}", flush=True)
        out["sensitivity"][level] = sens
    return out


def judge_c(c: dict) -> dict:
    lv = c["levels"]

    def gain(level, rows_ft, rows_mp):
        return [(f["tts_veh_h"] - m["tts_veh_h"]) / f["tts_veh_h"] for f, m in zip(rows_ft, rows_mp)]

    g = {level: gain(level, lv[level]["rows"]["FT"], lv[level]["rows"]["MP1"]) for level in lv}
    d6 = {"deterministic": g["moderate"][0] > 0, "seeds": int(sum(x > 0 for x in g["moderate"][1:]))}
    d7 = {"deterministic": g["high"][0] < g["moderate"][0],
          "seed_mean": float(np.mean(g["high"][1:])) < float(np.mean(g["moderate"][1:]))}
    return {"gain_MP1_vs_FT": {k: {"deterministic": v[0], "seed_mean": float(np.mean(v[1:])),
                                   "seed_min": float(np.min(v[1:])), "seed_max": float(np.max(v[1:]))}
                               for k, v in g.items()},
            "D6": {"cases": d6, "pass": d6["deterministic"] and d6["seeds"] >= 8},
            "D7": {"cases": d7, "pass": d7["deterministic"] and d7["seed_mean"]}}


# --------------------------------------------------------------------------- figures
COL = {"FT": "#4c72b0", "FT1": "#4c72b0", "FT2": "#8172b3", "MP1": "#dd8452", "MP2": "#c44e52", "ACT": "#55a868"}


def figures(a, b, c) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, oname in zip(axes, ("D1-D2", "D2-D1")):
        for cname in ("FT1", "FT2", "MP1", "MP2", "ACT"):
            s = np.array(a["series"][f"{oname}/{cname}"])
            ax.plot(np.arange(len(s)) * 30 / 60, s, label=cname, color=COL[cname])
        ax.axvline(60, color="grey", lw=0.8, ls="--")
        ax.set_title(f"2x2 grid, demand {oname.replace('-', ' then ')}")
        ax.set_xlabel("minute")
        ax.set_xlim(0, 150)
    axes[0].set_ylabel("vehicles in the network (incl. origin queues)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(OUT / "fig_signals_grid_2x2.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    x = [r["v_over_c"] for r in b["rows"]]
    ax.plot(x, [r["FT"] for r in b["rows"]], "o-", color=COL["FT"], label="fixed-time (30/30 s)")
    ax.plot(x, [r["ACT"] for r in b["rows"]], "s-", color=COL["ACT"], label="actuated (max 30 s)")
    xs = [r["v_over_c"] for r in b["rows"] if r["webster_uniform_s"] is not None]
    ax.plot(xs, [r["webster_uniform_s"] for r in b["rows"] if r["webster_uniform_s"] is not None], "k:",
            label="uniform delay formula (FT)")
    ax.set_xlabel("v / c of the fixed-time plan")
    ax.set_ylabel("mean delay per vehicle, minutes 10-50 (s)")
    ax.set_title("Isolated junction: actuated vs fixed-time")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "fig_signals_isolated.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, level in zip(axes, ("moderate", "high")):
        rows = c["levels"][level]["rows"]
        names = list(rows)
        for k, n in enumerate(names):
            vals = [x["tts_veh_h"] for x in rows[n][1:]]
            ax.scatter(np.full(len(vals), k) + np.linspace(-0.15, 0.15, len(vals)), vals, s=12, color=COL[n], alpha=0.6)
            ax.scatter([k], [rows[n][0]["tts_veh_h"]], marker="D", s=50, color="black", zorder=3)
        ax.set_xticks(range(len(names)), names)
        ax.set_title(f"3x3 city grid, {level} demand (black: deterministic)")
        ax.set_ylabel("total time spent (veh-h)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_signals_city_grid.png", dpi=130)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    a = part_a()
    b = part_b()
    c = part_c()
    verdicts = {**judge_a(a), "D8": b["D8"], "D9": b["D9"], **judge_c(c)}
    res = {"code": code_version(), "seconds": time.time() - t0, "noise": NOISE, "seeds": SEEDS, "dt_s": DT,
           "verdicts": verdicts, "part_a": a, "part_b": b, "part_c": c}
    (OUT / "signals_baselines.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    figures(a, b, c)
    print(json.dumps({k: v.get("pass") if isinstance(v, dict) else v for k, v in verdicts.items()}, indent=1))


if __name__ == "__main__":
    main()
