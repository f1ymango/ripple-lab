"""Stage 2 of the scenario generators (docs/scenario-generators-plan.md, tests
S2, S4-S8) on the training and validation districts. The held-out districts
are left alone until E3 has run.

    python -m experiments.osm_checks --workers 4"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")

import numpy as np


def job(key: str) -> dict:
    from ripple_lab import osm
    from ripple_lab.engine_unsim import Engine
    from ripple_lab.engine_uxsim import UxsimEngine
    from ripple_lab.generators import free_flow_paths, free_flow_tts_veh_h
    from tests.test_generators import check_conservation

    sc = osm.district(key)
    r = sc["rpl_osm"]
    row = {"links": len(sc["link"]), "junctions": sum(n["node_id"][0] == "J" for n in sc["node"]), "od_pairs": len(sc["demand"]),
           "radius_m": r["declared"]["radius_m"], "lanes_tagged": r["lanes_tagged_share"], "speed_tagged": r["speed_tagged_share"],
           "short_links_merged": r["short_links_merged"], "lane_km": r["final_lane_km"],
           "S7_lane_km_change": r["final_lane_km"] / r["kept_lane_km"] - 1, "unused_lane_km_share": 1 - r["kept_lane_km"] / r["simplified_lane_km"]}
    paths = free_flow_paths(sc)
    row["S4"] = all(d["destination_node_id"] in paths[d["origin_node_id"]][0] for d in sc["demand"])
    e = Engine(sc, 5.0, 3600.0)
    e.run(drop="moving")
    t0 = time.perf_counter()
    run = e.run(drop="moving")
    row["S2"], row["unsim_warm_s"] = True, round(time.perf_counter() - t0, 3)
    try:
        check_conservation(e, run)
        row["S5"] = True
    except AssertionError as err:
        row["S5"] = f"fails at {str(err)[:40]}".split("\n")[0]
    W = e.world()
    ends = [([l.id for l in nd.inlinks.values()], [l.id for l in nd.outlinks.values()]) for nd in W.NODES]
    row["S5_largest_gap_veh"] = max(float(np.abs(run.dep[i].sum(0) - run.arr[o].sum(0)).max()) for i, o in ends if i and o)
    light = copy.deepcopy(sc)  # S6: at 1% demand everyone takes a free-flow shortest path
    for d in light["demand"]:
        d["profile"]["veh_h"] = [v * 0.01 for v in d["profile"]["veh_h"]]
    r1 = Engine(light, 5.0, 3600.0).run(drop="moving")
    row["S6_ratio"] = r1.metrics["total_time_spent_veh_h"] / free_flow_tts_veh_h(light)
    u = UxsimEngine(sc, deltan=5, demand_dt_s=5.0, ignore_capacity_drop=True, horizon_s=3600).run_plain()
    row["S8"], row["uxsim_s"] = True, round(u.seconds, 3)
    row["tts_veh_h"] = {"UNsim": run.metrics["total_time_spent_veh_h"], "UXsim": u.metrics["total_time_spent_veh_h"]}
    return key, row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    from ripple_lab import osm
    from ripple_lab.provenance import code_version

    keys = [k for k, d in osm.districts().items() if d["split"] in ("train", "validation")]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = dict(ex.map(job, keys))
    for k, r in rows.items():
        print(k, json.dumps(r))
    change = np.array([r["S7_lane_km_change"] for r in rows.values()])
    s6 = np.array([r["S6_ratio"] for r in rows.values()])
    print(len(rows), "districts; S2, S4, S5, S8:", [all(r[s] is True for r in rows.values()) for s in ("S2", "S4", "S5", "S8")],
          "S5 fails", [k for k, r in rows.items() if r["S5"] is not True],
          "largest gap", max(r["S5_largest_gap_veh"] for r in rows.values()), "S7 worst", np.abs(change).max(), "S6 ratios", s6.min(), s6.max())
    path = Path("results/scenario_generators/districts.json")
    path.write_text(json.dumps({"code": code_version(), "districts": rows}, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
