"""Exit 2 of E3 (docs/e3-world-model.md, section 4): throughput of the world
model against UXsim on the same machine. Run with nothing else running.

    python -m experiments.e3_speed --split validation --model data/world_models/x.npz
    python -m experiments.e3_speed --split held-out --model models/world_model.npz --record
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

MINUTES = 45
_E = {}


def uxsim_job(a):
    """(simulation only, from a ready scenario to J), seconds, and J."""
    name, k = a
    from ripple_lab import osm
    from ripple_lab.engine_uxsim import UxsimEngine

    if name not in _E:
        _E[name] = osm.district(name)
        UxsimEngine(_E[name], deltan=5, demand_dt_s=5.0, ignore_capacity_drop=True, horizon_s=600).run_plain()  # warm
    if k < 0:
        time.sleep(0.5)
        return None
    t0 = time.perf_counter()
    e = UxsimEngine(_E[name], deltan=5, demand_dt_s=5.0, ignore_capacity_drop=True, horizon_s=MINUTES * 60)
    r = e.run_plain()
    J = float((r.arr - r.dep).sum() * e.dt / 3600)
    return r.seconds, time.perf_counter() - t0, J


def uxsim(name: str, procs: int, runs: int) -> dict:
    with ProcessPoolExecutor(procs) as ex:
        list(ex.map(uxsim_job, [(name, -1)] * procs * 2))
        t0 = time.perf_counter()
        rows = list(ex.map(uxsim_job, [(name, k) for k in range(runs)]))
        wall = time.perf_counter() - t0
    sim = np.array([r[0] for r in rows])
    return {"processes": procs, "runs": runs, "simulation_s": float(np.median(sim)), "scenario_to_J_s": float(np.median([r[1] for r in rows])),
            "per_s_simulation_only": procs / float(sim.mean()), "per_s_scenario_to_J": runs / wall}


def ours(name: str, params) -> dict:
    from ripple_lab import settings as st
    from ripple_lab import world_data as data
    from ripple_lab import world_fast as wf

    sc = data.scenario(name)
    g, r = data.graph(sc)
    net, rng = st.Network(sc), np.random.default_rng(1)
    runs = [st.candidates(rng, net, 12, 3, 16)[0] for _ in range(1)][0]
    base = data.arrivals(sc, runs[0].level[None], 5.0)[:1]
    t0 = time.perf_counter()
    wf.library()
    pre = wf.prepare(g, r)
    out = {"links": len(g.tf), "movements": len(g.mi), "destinations": r.od.shape[1], "prepare_s": time.perf_counter() - t0}
    for N in (1, 100, 1000):
        s = [np.stack([getattr(runs[k % 16], q) for k in range(N)]).astype(np.float32) for q in ("gate", "open_", "shut", "advice")]
        wf.rollout(pre, base, s, params, MINUTES)
        ts = []
        for _ in range(9):
            t0 = time.perf_counter()
            sp, _ = wf.rollout(pre, base, s, params, MINUTES)
            sp[:, 15:].sum(1)
            ts.append(time.perf_counter() - t0)
        out[f"N={N}"] = {"latency_s": float(np.median(ts)), "per_s": N / float(np.median(ts))}
    return out


def unsim(name: str) -> dict:
    """UNsim's own batched time (one core per run, as the truth runs were made)."""
    import jax

    from ripple_lab import world_data as data
    from ripple_lab.rollout import Batch

    b = Batch(data.scenario(name), horizon_s=MINUTES * 60)
    s = b.neutral()
    jax.block_until_ready(b.one(s))
    t0 = time.perf_counter()
    for _ in range(3):
        jax.block_until_ready(b.one(s))
    return {"one_run_s": (time.perf_counter() - t0) / 3}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="validation")
    p.add_argument("--model", default="none")
    p.add_argument("--runs", type=int, default=160)
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    from ripple_lab import closure, osm

    params = None if a.model == "none" else closure.load(a.model)[0]
    first = {}  # the first district of each city
    for k, d in osm.districts().items():
        if d["split"] == a.split:
            first.setdefault(k.split("-")[0], k)
    out = {"split": a.split, "model": a.model, "machine": platform.processor(), "threads": os.cpu_count(), "minutes": MINUTES, "networks": {}}
    for name in first.values():
        row = {"world_model": ours(name, params), "unlearned": ours(name, None), "unsim": unsim(name)}
        row["uxsim"] = [uxsim(name, n, a.runs) for n in (8, 16)]
        fast = row["world_model"]["N=1000"]["per_s"]
        row["times_uxsim_simulation_only"] = fast / max(u["per_s_simulation_only"] for u in row["uxsim"])
        row["times_uxsim_scenario_to_J"] = fast / max(u["per_s_scenario_to_J"] for u in row["uxsim"])
        out["networks"][name] = row
        print(name, json.dumps(row, indent=None, default=lambda x: round(x, 4)), flush=True)
    if a.record:
        from ripple_lab.provenance import code_version

        out["code"] = code_version()
        path = Path("results/e3") / f"speed_{a.split}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
