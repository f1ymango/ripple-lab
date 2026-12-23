"""How far does UNsim's own answer move when demand changes a little? A limit
for any world model: the same runs with every origin's demand multiplied by
independent factors 1 + e, e ~ N(0, size), against the unchanged runs
(docs/e3-world-model.md, section 5).

    python -m experiments.predictability --set train-dev --size 0.001"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")

import numpy as np

from experiments.world_data import DATA, scenario


def job(a):
    folder, name, size, runs = a
    import jax

    from ripple_lab.rollout import Batch, Setting

    jax.config.update("jax_compilation_cache_dir", str(DATA.parent / "jax_cache"))
    d = np.load(DATA / folder / f"{name}.npz")
    b = Batch(scenario(name))
    rng = np.random.default_rng(80_000)
    rows = np.arange(len(d["tts"]))[:runs]
    on, J = [], []
    for i in rows:
        s = Setting(*(d[f"set_{k}"][i].astype(float) for k in Setting._fields))
        s = s._replace(level=s.level * (1 + rng.normal(0, size, (s.level.shape[0], 1))))
        c = b.one(s)
        on.append(np.array(c.arr - c.dep)[2::2])
        tts = np.array(c.tts)
        J.append(tts[90] - tts[30])
    true_on = (d["arr"] - d["dep"])[rows][:, 2::2]
    true_J = d["tts"][rows][:, 90] - d["tts"][rows][:, 30]
    return name, (np.array(J) / true_J - 1).tolist(), float(np.abs(np.array(on) - true_on).sum()), float(true_on.sum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", default="train-dev")
    p.add_argument("--size", type=float, default=0.001)
    p.add_argument("--runs", type=int, default=24)
    p.add_argument("--names", default="")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    names = a.names.split(",") if a.names else sorted(x.stem for x in (DATA / a.set).glob("*.npz"))
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(job, [(a.set, n, a.size, a.runs) for n in names]))
    e = np.concatenate([r[1] for r in rows])
    out = {"set": a.set, "size": a.size, "runs": len(e), "within_15pct": float(np.mean(np.abs(e) <= 0.15)),
           "median_abs_err": float(np.median(np.abs(e))), "p90_abs_err": float(np.quantile(np.abs(e), 0.9)),
           "count_rel_mae": sum(r[2] for r in rows) / sum(r[3] for r in rows),
           "networks": {r[0]: {"within_15pct": float(np.mean(np.abs(r[1]) <= np.array(0.15))), "count_rel_mae": r[2] / r[3]} for r in rows}}
    print(json.dumps(out, indent=1))
    if a.record:
        from ripple_lab.provenance import code_version

        path = Path("results/e3") / f"predictability_{a.set}_{a.size}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**out, "code": code_version()}, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
