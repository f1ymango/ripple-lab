"""Ripple map from the world model, gradient against perturbation, UNsim as
the reference (docs/ripple-map-gradient.md).

    python -m experiments.ripple_world --split validation            # rehearsal, not recorded
    python -m experiments.ripple_world --split held-out --record"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")

import numpy as np

START, PERIODS, LEVEL = 3, 12, 1.1
NARROW, CLOSE, LOSS = 40, 20, 0.25


def job(a):
    name, seed = a
    import jax

    from experiments.e3 import spearman
    from ripple_lab import ripple_world as rw
    from ripple_lab import settings as st
    from ripple_lab import world_data as data
    from ripple_lab.rollout import Batch, Setting

    jax.config.update("jax_compilation_cache_dir", "data/jax_cache")
    sc = data.scenario(name)
    b, net, rng = Batch(sc), st.Network(sc), np.random.default_rng(seed)
    base = st.neutral(net, PERIODS)
    base = base._replace(level=base.level * LEVEL)

    def truth(s):
        c = b.one(s)
        on = np.array(c.arr - c.dep)[2::2]
        tts = np.array(c.tts)[::2]
        return tts[60] - tts[15], on[15:].sum(0) / 60, np.array(c.arr[-1] - c.arr[30])

    J0, per0, used = truth(base)
    busy = [i for i in net.inner if used[i] >= 60]
    shut = [i for i in net.closable() if used[i] >= 60]
    narrow = rng.choice(busy, min(NARROW, len(busy)), replace=False)
    close = rng.choice(shut, min(CLOSE, len(shut)), replace=False)
    runs = [base]
    for i in narrow:
        s = Setting(*(x.copy() for x in base))
        s.open_[i, START:] = 1 - LOSS
        runs.append(s)
    for i in close:
        s = Setting(*(x.copy() for x in base))
        s.shut[i, START:] = 1.0
        runs.append(s)
    true = [truth(s) for s in runs[1:]]
    dJ = np.array([x[0] - J0 for x in true])
    dper = np.stack([x[1] - per0 for x in true])
    # the world model
    g, r = data.graph(sc)
    a = data.arrivals(sc, base.level[None])[0]
    many = [np.stack([getattr(s, k) for s in runs]).astype(np.float32) for k in ("gate", "open_", "shut", "advice")]
    one = tuple(x[0] for x in many)
    seconds = {}
    t = time.perf_counter()
    p_J, p_per = rw.perturbed(g, r, a, many)
    seconds["perturbation"] = time.perf_counter() - t
    n = len(narrow)
    change = np.zeros((n, *one[1].shape), np.float32)
    change[np.arange(n), narrow, START:] = -LOSS
    t = time.perf_counter()
    g_J, g_per = rw.gradient(g, r, a, one, change)
    seconds["gradient, forward"] = time.perf_counter() - t
    t = time.perf_counter()
    all_links = rw.slopes(g, r, a, one)
    seconds["gradient, reverse"] = time.perf_counter() - t
    rev = -LOSS * all_links[narrow, START:].sum(1)
    from ripple_lab import world_fast as wf

    pre = wf.prepare(g, r)
    wf.rollout(pre, a[None], many)
    t = time.perf_counter()
    wf.rollout(pre, a[None], [np.repeat(x[:1], len(net.inner) + 1, 0) for x in many])
    seconds["perturbation of every inner link, compiled"] = time.perf_counter() - t

    def compare(rows, J, per):
        t_J, t_per = dJ[rows], dper[rows]
        seen = np.abs(t_J) > max(2.0, 0.02 * J0)
        jac = []
        for x, y, dx, dy in zip(per, t_per, J, t_J):
            A = {(i, x[i] > 0) for i in np.nonzero(np.abs(x) > max(2.0, 0.05 * abs(dx)))[0]}
            B = {(i, y[i] > 0) for i in np.nonzero(np.abs(y) > max(2.0, 0.05 * abs(dy)))[0]}
            if B:
                jac.append(len(A & B) / len(A | B))
        return {"levers": len(t_J), "significant": int(seen.sum()), "sign_right": int((np.sign(J)[seen] == np.sign(t_J)[seen]).sum()),
                "spearman": spearman(J, t_J), "jaccard": jac, "zero": int(np.sum(np.abs(J) < 1e-6)),
                "dJ": np.round(J, 3).tolist(), "true_dJ": np.round(t_J, 3).tolist()}

    k = slice(0, n), slice(n, None)
    return name, {"J": float(J0), "links": len(net.links), "seconds": seconds,
                  "forward_reverse_gap": float(np.abs(g_J - rev).max() / max(np.abs(rev).max(), 1e-9)),
                  "narrow by gradient": compare(k[0], g_J, g_per), "narrow by perturbation": compare(k[0], p_J[k[0]], p_per[k[0]]),
                  "close by perturbation": compare(k[1], p_J[k[1]], p_per[k[1]])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="validation")
    p.add_argument("--workers", type=int, default=9)
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    from ripple_lab import osm

    names = [k for k, d in osm.districts().items() if d["split"] == a.split]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = dict(ex.map(job, [(n, 90_000 + i) for i, n in enumerate(names)]))
    out = {"split": a.split, "summary": {}, "networks": rows}
    for kind in ("narrow by gradient", "narrow by perturbation", "close by perturbation"):
        x = [r[kind] for r in rows.values()]
        jac = [j for r in x for j in r["jaccard"]]
        out["summary"][kind] = {"levers": sum(r["levers"] for r in x), "significant": sum(r["significant"] for r in x),
                                "sign": sum(r["sign_right"] for r in x) / max(sum(r["significant"] for r in x), 1),
                                "spearman_median": float(np.nanmedian([r["spearman"] for r in x])),
                                "jaccard_mean": float(np.mean(jac)) if jac else None, "with_footprint": len(jac),
                                "exactly_zero": sum(r["zero"] for r in x)}
        print(kind, out["summary"][kind])
    out["seconds_median"] = {k: float(np.median([r["seconds"][k] for r in rows.values()])) for k in next(iter(rows.values()))["seconds"]}
    print(out["seconds_median"])
    if a.record:
        from ripple_lab.provenance import code_version

        out["code"] = code_version()
        path = Path("results/ripple_world") / f"{a.split}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
