"""UXsim adapter: cross-engine comparison with UNsim and Python vs C++ timing.

Phase 2, L0, checklist row "UXsim mesoscopic adapter". Declared before the
run in docs/uxsim-adapter.md (sections 3 and 3b).

    python -m experiments.uxsim_adapter compare   # writes results/uxsim_adapter/compare.json
    python -m experiments.uxsim_adapter compare2  # stage 2 levers: compare_stage2.json
    python -m experiments.uxsim_adapter timing    # writes results/uxsim_adapter/timing.json
    python -m experiments.uxsim_adapter figures

Both engines run without the capacity drop (UXsim has none). Total time
spent and bottleneck discharge are compared against E2's tolerances (±15%,
±5%) as the expectation, not as a pass condition.
"""

from __future__ import annotations

import copy
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from ripple_lab import scenario as spec
from ripple_lab.engine_unsim import Engine
from ripple_lab.engine_uxsim import UxsimEngine, version
from ripple_lab.provenance import code_version

LAB = Path(__file__).resolve().parents[1]
SCEN = LAB / "scenarios"
OUT = LAB / "results" / "uxsim_adapter"

# name -> (file, variant, bottleneck links, discharge window in minutes)
CASES = {
    "e1_normal": ("e1_corridor.json", None, ["M8"], (60, 150)),
    "e1_incident": ("e1_corridor.json", "incident", ["M3"], (50, 75)),
    "two_routes": ("two_routes.json", None, ["b1"], (30, 150)),
    "daganzo_spillback": ("daganzo_spillback.json", None, ["b1"], (30, 150)),
    "braess_dynamic": ("braess_dynamic.json", None, ["A1-A", "B1-E"], (30, 150)),
}


def load(name):
    f, variant, _, _ = CASES[name]
    sc = copy.deepcopy(spec.load(SCEN / f, variant))
    if "physics" in sc:
        sc["physics"].pop("capacity_drop", None)  # neither engine runs the drop here
    return sc


def compare() -> dict:
    out = {}
    for name, (_, _, bott, (a, b)) in CASES.items():
        sc = load(name)
        u = Engine(sc).run()
        x = UxsimEngine(sc, cpp=True).run()
        tts_u, tts_x = u.metrics["total_time_spent_veh_h"], x.metrics["total_time_spent_veh_h"]
        dis_u = sum(u.link_outflow_veh_h(l, a, b) for l in bott)
        dis_x = sum(x.link_outflow_veh_h(l, a, b) for l in bott)
        out[name] = {
            "unsim": u.metrics, "uxsim": x.metrics,
            "tts_rel": tts_x / tts_u - 1, "tts_within_15pct": abs(tts_x / tts_u - 1) <= 0.15,
            "bottleneck": bott, "window_min": [a, b], "discharge_unsim_veh_h": dis_u, "discharge_uxsim_veh_h": dis_x,
            "discharge_rel": dis_x / dis_u - 1, "discharge_within_5pct": abs(dis_x / dis_u - 1) <= 0.05,
        }
        print(f"{name:18s} TTS UNsim {tts_u:8.1f} UXsim {tts_x:8.1f} ({tts_x / tts_u - 1:+.1%})  "
              f"discharge {dis_u:7.0f} {dis_x:7.0f} ({dis_x / dis_u - 1:+.1%})", flush=True)
    # deltan sensitivity on E1 normal (declared, section 4)
    sc = load("e1_normal")
    x1 = UxsimEngine(sc, cpp=True, deltan=1).run()
    out["e1_normal_deltan1"] = {"uxsim": x1.metrics,
                                "tts_rel_to_deltan5": x1.metrics["total_time_spent_veh_h"]
                                / out["e1_normal"]["uxsim"]["total_time_spent_veh_h"] - 1}
    return out


def _signal_case(file: str, make, label: str) -> dict:
    sc = spec.load(SCEN / file)
    e = Engine(sc, dt_s=1.0)
    t0 = time.perf_counter()
    u = e.run(make(e), control_period_s=1.0)
    su = time.perf_counter() - t0
    ue = UxsimEngine(sc, cpp=True)
    x = ue.run(make(ue.e), control_period_s=1.0)
    tts_u, tts_x = u.metrics["total_time_spent_veh_h"], x.metrics["total_time_spent_veh_h"]
    # post-hoc sensitivity (section 5.5): approaches capped at capacity while green
    uc = UxsimEngine(sc, cpp=True, cap_signal_approaches=True)
    tts_c = uc.run(make(uc.e), control_period_s=1.0).metrics["total_time_spent_veh_h"]
    print(f"{label:28s} TTS UNsim {tts_u:8.1f} UXsim {tts_x:8.1f} ({tts_x / tts_u - 1:+.1%})  "
          f"capped {tts_c:8.1f} ({tts_c / tts_u - 1:+.1%})  time {su:.1f} s vs {x.seconds:.1f} s", flush=True)
    return {"unsim": u.metrics, "uxsim": x.metrics, "tts_rel": tts_x / tts_u - 1,
            "tts_within_15pct": abs(tts_x / tts_u - 1) <= 0.15, "uxsim_dt_s": ue.dt, "deltan": ue.deltan,
            "unsim_python_path_s": su, "uxsim_stepped_s": x.seconds,
            "sensitivity_capped_approaches": {"tts_veh_h": tts_c, "tts_rel": tts_c / tts_u - 1}}


def compare2() -> dict:
    """Stage 2 levers (section 3b): signals, turning fractions, a speed limit."""
    from ripple_lab.signal_scenarios import kouvelas_plan, D1
    from ripple_lab.signals import FixedTime, MaxPressure, static_link_flows, webster_plan

    out = {}
    out["signal_isolated_webster_ft"] = _signal_case(
        "signal_isolated.json", lambda e: FixedTime(e, webster_plan(e, static_link_flows(e, 0, 30), 60.0)),
        "isolated, Webster FT 60 s")
    out["signal_grid_2x2_ft1"] = _signal_case("signal_grid_2x2.json", lambda e: FixedTime(e, kouvelas_plan(D1)),
                                              "grid 2x2, FT1")
    out["signal_grid_2x2_mp1"] = _signal_case(
        "signal_grid_2x2.json", lambda e: MaxPressure(e, "switch", interval_s=31.0, cycle_s=62.0), "grid 2x2, MP1")
    out["signal_city_grid_webster_ft"] = _signal_case(
        "signal_city_grid.json", lambda e: FixedTime(e, webster_plan(e, static_link_flows(e, 0, 80), 90.0)),
        "city grid, Webster FT 90 s")
    out["signal_city_grid_mp1"] = _signal_case(
        "signal_city_grid.json", lambda e: MaxPressure(e, "switch", interval_s=45.0, cycle_s=90.0),
        "city grid, MP1")
    # E1 normal with 80 km/h on the speed_lane_drop lever, both without the capacity drop
    sc = load("e1_normal")
    limit = lambda obs: {"speed_lane_drop": 80.0}  # noqa: E731
    u = Engine(sc).run(limit)
    x = UxsimEngine(sc, cpp=True).run(limit)
    tts_u = u.metrics["total_time_spent_veh_h"] + u.metrics["limit_delay_veh_h"]
    tts_x = x.metrics["total_time_spent_veh_h"]
    dis_u, dis_x = u.link_outflow_veh_h("M8", 60, 150), x.link_outflow_veh_h("M8", 60, 150)
    out["e1_normal_limit_80"] = {
        "unsim": u.metrics, "uxsim": x.metrics, "unsim_tts_plus_limit_delay": tts_u, "tts_rel": tts_x / tts_u - 1,
        "tts_within_15pct": abs(tts_x / tts_u - 1) <= 0.15, "discharge_unsim_veh_h": dis_u,
        "discharge_uxsim_veh_h": dis_x, "discharge_rel": dis_x / dis_u - 1}
    print(f"{'E1 normal, 80 km/h':28s} TTS UNsim {tts_u:8.1f} (incl. limit delay "
          f"{u.metrics['limit_delay_veh_h']:.1f}) UXsim {tts_x:8.1f} ({tts_x / tts_u - 1:+.1%})  "
          f"discharge {dis_u:.0f} {dis_x:.0f} ({dis_x / dis_u - 1:+.1%})", flush=True)
    return out


def grid(n: int, spacing_km: float = 0.5, veh_h: float = 500.0, minutes: float = 60.0) -> dict:
    """An n x n two-way grid of one-lane roads (50 km/h, 1,800 veh/h), DUO;
    each west-edge node sends veh_h to the opposite east-edge node and each
    north-edge node to the opposite south-edge node."""
    nodes = [{"node_id": f"n{i}_{j}", "x_coord": i * spacing_km, "y_coord": j * spacing_km}
             for i in range(n) for j in range(n)]
    links = []
    for i in range(n):
        for j in range(n):
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = i + di, j + dj
                if 0 <= a < n and 0 <= b < n:
                    links.append({"link_id": f"n{i}_{j}-n{a}_{b}", "from_node_id": f"n{i}_{j}",
                                  "to_node_id": f"n{a}_{b}", "directed": True, "length": spacing_km, "lanes": 1,
                                  "free_speed": 50.0, "capacity": 1800.0, "facility_type": "road"})
    prof = {"minutes": [0, minutes], "veh_h": [veh_h, veh_h]}
    demand = [{"origin_node_id": f"n0_{j}", "destination_node_id": f"n{n - 1}_{j}", "profile": prof} for j in range(n)]
    demand += [{"origin_node_id": f"n{i}_{n - 1}", "destination_node_id": f"n{i}_0", "profile": prof} for i in range(n)]
    return {"ripple_scenario": "0.1", "name": f"grid_{n}x{n}", "config": {}, "node": nodes, "link": links,
            "demand": demand, "behaviour": {"model": "dynamic_user_optimum", "update_interval_s": 300}}


def _time(ue: UxsimEngine, repeats: int) -> dict:
    ue.run_plain()  # warm-up
    secs = [ue.run_plain().seconds for _ in range(repeats)]
    return {"median_s": statistics.median(secs), "runs_s": secs}


def timing(repeats: int = 5) -> dict:
    cases = {"e1_normal": load("e1_normal"), "braess_dynamic": load("braess_dynamic"),
             "grid_5x5": grid(5), "grid_10x10": grid(10)}
    out = {"cpu_count": os.cpu_count(), "repeats": repeats}
    for name, sc in cases.items():
        row = {"links": len(sc["link"])}
        for label, kw in (("cpp_1_thread", dict(cpp=True, threads=1)), ("cpp_all_threads", dict(cpp=True, threads=-1)),
                          ("python", dict(cpp=False))):
            ue = UxsimEngine(sc, **kw)
            row["steps"], row["platoons"] = ue.tsize, len(ue.platoons())
            row[label] = _time(ue, repeats)
            print(f"{name:15s} {label:16s} median {row[label]['median_s']:.3f} s", flush=True)
        row["python_over_cpp_1_thread"] = row["python"]["median_s"] / row["cpp_1_thread"]["median_s"]
        out[name] = row
    return out


def figures():
    import matplotlib.pyplot as plt

    cmp_ = json.loads((OUT / "compare.json").read_text())["results"]
    tim = json.loads((OUT / "timing.json").read_text())["results"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    names = list(CASES)
    xs = np.arange(len(names))
    ax[0].bar(xs - 0.2, [100 * cmp_[n]["tts_rel"] for n in names], 0.4, label="total time spent")
    ax[0].bar(xs + 0.2, [100 * cmp_[n]["discharge_rel"] for n in names], 0.4, label="bottleneck discharge")
    for y in (15, -15):
        ax[0].axhline(y, color="C0", ls=":", lw=1)
    for y in (5, -5):
        ax[0].axhline(y, color="C1", ls=":", lw=1)
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set_xticks(xs, [n.replace("_", "\n") for n in names], fontsize=8)
    ax[0].set(ylabel="UXsim vs UNsim (%)", title="UXsim against UNsim, no capacity drop\n(dotted: E2 tolerances)")
    ax[0].legend(fontsize=8)
    tn = [n for n in tim if isinstance(tim[n], dict)]
    xs = np.arange(len(tn))
    for k, (label, c) in enumerate((("python", "C3"), ("cpp_1_thread", "C0"), ("cpp_all_threads", "C2"))):
        ax[1].bar(xs + (k - 1) * 0.27, [tim[n][label]["median_s"] for n in tn], 0.27, label=label.replace("_", " "),
                  color=c)
    ax[1].set_yscale("log")
    ax[1].set_xticks(xs, [f"{n}\n({tim[n]['links']} links)" for n in tn], fontsize=8)
    ax[1].set(ylabel="seconds per run (median)", title="UXsim run time by mode")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_uxsim_adapter.png", dpi=150)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    part = sys.argv[1] if len(sys.argv) > 1 else "compare"
    meta = {"uxsim": version(), "code": code_version(), "date": time.strftime("%Y-%m-%d")}
    if part == "compare":
        res = compare()
        (OUT / "compare.json").write_text(json.dumps({"experiment": "UXsim vs UNsim, no drop", **meta,
                                                      "results": res}, indent=1, default=float))
    elif part == "compare2":
        res = compare2()
        (OUT / "compare_stage2.json").write_text(json.dumps({"experiment": "UXsim vs UNsim, stage 2 levers", **meta,
                                                             "results": res}, indent=1, default=float))
    elif part == "timing":
        res = timing()
        (OUT / "timing.json").write_text(json.dumps({"experiment": "UXsim Python vs C++ run time", **meta,
                                                     "results": res}, indent=1, default=float))
    elif part == "figures":
        figures()
    else:
        raise SystemExit(f"unknown part {part!r}")


if __name__ == "__main__":
    main()
