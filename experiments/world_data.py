"""Truth runs for the world model (docs/e3-world-model.md): UNsim with
drop="moving", one file per network in data/world/<set>/ (not in git; every
file is a function of the seeds below).

    python -m experiments.world_data train --runs 120     # OSM training districts
    python -m experiments.world_data grids --runs 40 --count 48
    python -m experiments.world_data validation --runs 60
    python -m experiments.world_data cases --split validation --cases 8 --count 16

``cases`` are the evaluation runs: one situation and ``count`` lever settings
applied from minute 15 on, do nothing first."""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")  # one core per run

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data" / "world"
START = 3  # evaluation levers act from period 3 (minute 15)
SEEDS = {"train": 10_000, "grids": 20_000, "validation": 30_000, "cases-train": 40_000, "cases-validation": 50_000,
         "cases-held-out": 60_000, "cases-reserve": 70_000}


def scenario(name: str) -> dict:
    from ripple_lab import osm
    from ripple_lab.generators import grid

    return grid(int(name[5:]), family="route_choice") if name.startswith("grid-") else osm.district(name)


def job(a):
    name, out, seed, runs, cases, count = a
    from ripple_lab import settings as st
    from ripple_lab.rollout import Batch

    import jax

    jax.config.update("jax_compilation_cache_dir", str(DATA.parent / "jax_cache"))
    t0 = time.time()
    sc = scenario(name)
    b, net = Batch(sc), st.Network(sc)
    rng = np.random.default_rng(seed)
    S, notes = [], []
    if cases:
        for c in range(cases):
            s, n = st.candidates(rng, net, b.periods, START, count)
            S += s
            notes += [{**x, "case": c} for x in n]
    else:
        for _ in range(runs):
            s, n = st.training_run(rng, net, b.periods)
            S.append(s)
            notes.append(n)
    t1 = time.time()
    C = [b.jax.tree.map(np.asarray, b.one(s)) for s in S]
    seconds = time.time() - t1
    f32 = lambda xs: np.stack(xs).astype(np.float32)  # noqa: E731
    path = Path(out) / f"{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, arr=f32([c.arr for c in C]), dep=f32([c.dep for c in C]), queue=f32([c.queue for c in C]),
             turn=f32([c.turn[::2] for c in C]), tts=np.stack([c.tts for c in C]),
             move_in=b.move_in, move_out=b.move_out, notes=json.dumps(notes),
             **{f"set_{k}": f32([getattr(s, k) for s in S]) for k in st.Setting._fields})
    left = [float((c.arr[-1] - c.dep[-1]).sum() + c.queue[-1].sum()) for c in C]
    return name, b.n, len(S), round(seconds / len(S), 2), round(time.time() - t0, 1), float(np.mean(np.array(left) > 50))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["train", "grids", "validation", "cases"])
    p.add_argument("--split", default="validation")
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--count", type=int, default=16)
    p.add_argument("--cases", type=int, default=8)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--tag", default="")
    a = p.parse_args()
    from ripple_lab import osm

    ds = osm.districts()
    key = a.what if a.what != "cases" else f"cases-{a.split}"
    if a.what == "grids":
        names = [f"grid-{i}" for i in range(1, a.count + 1)]
    else:
        names = [k for k, d in ds.items() if d["split"] == (a.split if a.what == "cases" else a.what)]
    out = DATA / (key + a.tag)
    jobs = [(n, str(out), SEEDS[key] + i, a.runs, a.cases if a.what == "cases" else 0, a.count) for i, n in enumerate(names)]
    t = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(job, jobs):
            print(f"{r[0]:26s} links={r[1]:4d} runs={r[2]:4d} {r[3]:.2f} s/run, {r[4]:.0f} s, stuck at the end {r[5]:.0%}", flush=True)
    print(f"{key}: {len(jobs)} networks in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
