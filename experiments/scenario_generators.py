"""Scenario generators, stage 1: synthetic grids (docs/scenario-generators-plan.md).

1. S5 on twenty grids drawn from seeds 0-19 (size and family from the seed):
   conservation over a 60-minute run under drop="moving".
2. Run time against size (G4): n = 3-10, both families, one seed each.
   The first run on an engine includes JAX compilation. Warm run time is the
   median of three further runs (a first version timed one warm run; its
   10x10 signal grid came out at 2.2 s, which did not reproduce).
3. Grids that end with vehicles still waiting are rerun under no drop and
   drop="ltm", to tell the network's own gridlock from the jam model's.
4. Part "cliff" (run on its own): finding A of the plan's section 6. The
   route-choice grids 3x3 to 6x6 (seeds 103-106) at demand levels around 1,
   under drop="ltm" and drop="moving", and for the 3x3 grid at level 1 the
   steps at which its first links are held and the intake of J1_1-J2_1
   around the first coasting constraint.

Signal grids run a Webster fixed-time plan for the peak (60 s cycle) with
the controller called every step. Route-choice grids run UNsim's reactive
route choice every 300 s.

Run from lab/:  python -m experiments.scenario_generators [cliff]
Writes results/scenario_generators/grids.json (parts 1-3) or cliff.json.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

from ripple_lab import generators as g
from ripple_lab.engine_unsim import Engine
from ripple_lab.provenance import code_version
from ripple_lab.signals import FixedTime, static_link_flows, webster_plan
from tests.test_generators import check_conservation

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / "results" / "scenario_generators"
HORIZON_S = 3600.0


def _run(engine, sc, dt, drop="moving"):
    if sc["behaviour"]["model"] == "fixed_splits":
        plan = webster_plan(engine, static_link_flows(engine, 10, 30), g.CYCLE_S)
        return engine.run(FixedTime(engine, plan), control_period_s=dt, drop=drop)
    return engine.run(drop=drop)


def measure(sc: dict, timing: bool) -> dict:
    dt = g.step_s(sc)
    t0 = time.perf_counter()
    engine = Engine(sc, dt, horizon_s=HORIZON_S)
    run = _run(engine, sc, dt)
    first = time.perf_counter() - t0
    row = {"n": int(round(sum(nd["node_id"].startswith("J") for nd in sc["node"]) ** 0.5)),
           "family": "signals" if sc["behaviour"]["model"] == "fixed_splits" else "route_choice",
           "links": len(sc["link"]), "pieces": len(engine.all_pieces),
           "destinations": len({r["destination_node_id"] for r in sc["demand"]}),
           "od_rows": len(sc["demand"]), "step_s": dt, "steps": int(HORIZON_S / dt),
           "first_run_s": first,
           "tts_veh_h": run.metrics["total_time_spent_veh_h"], "free_flow_tts_veh_h": g.free_flow_tts_veh_h(sc),
           "final_queue_veh": run.final_queue,
           "largest_link_vc_minutes_10_30": max(
               run.link_outflow_veh_h(l["link_id"], 10, 30) / (l["lanes"] * l["capacity"]) for l in sc["link"])}
    try:
        check_conservation(engine, run)
        row["s5_conservation"] = "pass"
    except AssertionError as err:
        row["s5_conservation"] = f"fail: {err}"
    if timing:
        warm = []
        for _ in range(3):
            t0 = time.perf_counter()
            _run(engine, sc, dt)
            warm.append(time.perf_counter() - t0)
        row["warm_runs_s"] = warm
        row["warm_run_s_median"] = float(sorted(warm)[1])
    if run.final_queue > 1e-6:  # vehicles still waiting: the same grid without the jam model
        row["left_waiting_other_drops"] = {
            str(d): {"tts_veh_h": r.metrics["total_time_spent_veh_h"], "final_queue_veh": r.final_queue}
            for d in (None, "ltm") for r in [_run(engine, sc, dt, d)]}
    return row


def cliff() -> dict:
    """Finding A: TTS and vehicles left against the demand level, and the
    start of the cascade on the 3x3 grid at level 1 under drop="moving"."""
    levels = {}
    for n, vcs in ((3, (0.8, 0.85, 0.9, 0.95, 1.0, 1.05)), (4, (1.0, 1.05, 1.1, 1.2)),
                   (5, (1.0, 1.05, 1.1, 1.2)), (6, (1.0, 1.05, 1.1, 1.2))):
        for vc in vcs:
            sc = g.grid(100 + n, n=n, family="route_choice", demand_vc=vc)
            dt = g.step_s(sc)
            engine = Engine(sc, dt, horizon_s=HORIZON_S)
            row = {"free_flow_tts_veh_h": g.free_flow_tts_veh_h(sc)}
            for d in ("ltm", "moving"):
                r = engine.run(drop=d)
                row[d] = {"tts_veh_h": r.metrics["total_time_spent_veh_h"], "final_queue_veh": r.final_queue}
            levels[f"{n}x{n} demand_vc {vc}"] = row
            print("cliff", n, vc, row, flush=True)
    sc = g.grid(103, n=3, family="route_choice")
    dt = g.step_s(sc)
    engine = Engine(sc, dt, horizon_s=HORIZON_S)
    names = [lk.name for lk in sorted(engine.world().LINKS, key=lambda lk: lk.id)]
    cascade = {}
    for d in ("ltm", "moving"):
        r = engine.run(drop=d)
        flagged = [(int(r.dropped[i].argmax()), names[i]) for i in range(len(names)) if r.dropped[i].any()]
        held = {"first_flagged_links": [{"step": s, "minute": s * dt / 60, "link": nm} for s, nm in sorted(flagged)[:6]]}
        i = names.index("J1_1-J2_1")
        held["J1_1-J2_1_inflow_veh_h_steps_225_260"] = (np.diff(r.arr[i, 225:262]) / dt * 3600).tolist()
        cascade[d] = held
    return {"step_s": dt, "levels": levels, "cascade_3x3_demand_vc_1": cascade}


def main(parts=()):
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {"code": code_version(), "date": time.strftime("%Y-%m-%d"),
            "machine": {"platform": platform.platform(), "processor": platform.processor(), "cpus": os.cpu_count()}}
    if "cliff" in parts:
        (OUT / "cliff.json").write_text(json.dumps({
            "experiment": "scenario generators, finding A: route-choice grids against the demand level, drop='ltm' and drop='moving'",
            **meta, "horizon_s": HORIZON_S, "results": cliff()}, indent=2))
        return
    s5 = {}
    for seed in range(20):
        s5[str(seed)] = measure(g.grid(seed), timing=False)
        print("S5", seed, {k: s5[str(seed)][k] for k in ("n", "family", "step_s", "first_run_s", "s5_conservation")},
              flush=True)
    sizes = {}
    for family in g.FAMILIES:
        for n in range(3, 11):
            r = measure(g.grid(100 + n, n=n, family=family), timing=True)
            sizes[f"{family} {n}x{n}"] = r
            print("size", family, n, {k: r[k] for k in ("links", "step_s", "first_run_s", "warm_run_s_median")},
                  flush=True)
    (OUT / "grids.json").write_text(json.dumps({
        "experiment": "scenario generators, stage 1: synthetic grids (S5 on 20 grids; run time against size; grids left with vehicles waiting rerun without the jam model)",
        **meta, "horizon_s": HORIZON_S, "drop": "moving",
        "results": {"s5_twenty_grids": s5, "run_time_by_size": sizes}}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
