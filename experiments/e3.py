"""E3 (docs/e3-world-model.md): the world model against UNsim on evaluation
cases it was not trained on.

    python -m experiments.e3 --split validation --model none
    python -m experiments.e3 --split validation --model data/world_models/seed0.npz
    python -m experiments.e3 --split held-out --model models/world_model.npz --record
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")

import jax
import jax.numpy as jnp
import numpy as np

from ripple_lab import closure
from ripple_lab import world_data as data
from ripple_lab import world_model as wm

WINDOWS = {"15-45": (15, 45), "15-30": (15, 30), "0-60": (0, 60)}
STUCK = 50  # vehicles left at the end


def predict(t: data.Truth, members, chunk: int = 32):
    """Each ensemble member's vehicles on links, waiting and time spent per
    minute, and its conservation error. ``members``: closures, or [None]."""
    n, M, D, O = data.SIZES[data.size_of(t)]
    q = data.pad(t, (n, M, D, O))
    w = data.start(n, D, O)
    out = []
    for m in members:
        f = _compiled((n, M, D, O), m is not None)
        rows = []
        for k in range(0, len(t.arrivals), chunk):
            s = slice(k, k + chunk)
            rows.append(jax.tree.map(np.asarray, f(m, q.g, q.r, w, q.arrivals[s], *(x[s] for x in q.setting))))
        out.append(tuple(np.concatenate(x) for x in zip(*rows)))
    return out


_cache = {}


def _compiled(size, learned):
    key = (size, learned)
    if key not in _cache:
        def one(params, g, r, w, arrivals, *setting):
            correct = closure.correct(params) if learned else None
            end, on, queue, spent, _ = wm.rollout(g, r, arrivals, setting, correct, sweeps=2, w=w)
            up, dn = end.core.up[-1], end.core.dn[-1]
            total = jnp.sum(arrivals)
            entered = jnp.sum(jnp.where(g.origin >= 0, up, 0.0))
            gone = jnp.sum(jnp.where(g.exit, dn, 0.0))
            gap = jnp.maximum(jnp.abs(entered + jnp.sum(queue[-1]) - total), jnp.abs(entered - gone - jnp.sum(on[-1])))
            return on, queue, spent, gap / total
        _cache[key] = jax.jit(jax.vmap(one, in_axes=(None, None, None, None) + (0,) * 5))
    return _cache[key]


def spearman(a, b):
    from scipy.stats import rankdata

    a, b = rankdata(a), rankdata(b)
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else np.nan


def evaluate(folder: str, members, names=None) -> dict:
    """The declared metrics over every case of a folder; J from the ensemble mean."""
    per = {}
    for name in names or data.names(folder):
        t = data.load(folder, name)
        pred = predict(t, members)
        n = t.on.shape[2]
        spent = np.mean([p[2] for p in pred], axis=0)
        cum = np.concatenate([np.zeros((len(spent), 1)), np.cumsum(spent, axis=1)], axis=1)
        case = np.array([x["case"] for x in t.notes])
        on = np.mean([p[0][:, :, :n] for p in pred], axis=0)
        row = {"level": t.level, "case": case, "kind": [("+".join(l["kind"] for l in x["levers"]) or "none") for x in t.notes],
               "stuck": (t.on[:, -1].sum(1) + t.queue[:, -1].sum(1)) > STUCK, "gap": max(float(p[3].max()) for p in pred),
               "count": np.abs(on - t.on).sum((1, 2)), "count_of": t.on.sum((1, 2))}
        for w, (a, b) in WINDOWS.items():
            row[w] = (cum[:, b] - cum[:, a], t.tts[:, b] - t.tts[:, a])
        per[name] = row
    return per


def summary(per: dict, window: str = "15-45") -> dict:
    err, rho, right, big, regret = [], [], 0, 0, []
    stuck = np.concatenate([p["stuck"] for p in per.values()])
    for p in per.values():
        J, Jt = p[window]
        err.append((J - Jt) / Jt)
        for c in np.unique(p["case"]):
            k = np.nonzero(p["case"] == c)[0]
            d, dt = J[k[1:]] - J[k[0]], Jt[k[1:]] - Jt[k[0]]
            rho.append(spearman(d, dt))
            see = np.abs(dt) > max(2.0, 0.02 * Jt[k[0]])
            right += int((np.sign(d[see]) == np.sign(dt[see])).sum())
            big += int(see.sum())
            best = int(np.argmin(J[k]))  # what acting on the model would give
            regret.append((Jt[k][best] - Jt[k].min()) / Jt[k[0]])
    e = np.concatenate(err)
    return {"runs": len(e), "T1_within_15pct": float(np.mean(np.abs(e) <= 0.15)), "median_abs_err": float(np.median(np.abs(e))),
            "p90_abs_err": float(np.quantile(np.abs(e), 0.9)), "bias": float(e.mean()),
            "T1_not_stuck": float(np.mean(np.abs(e[~stuck]) <= 0.15)), "stuck_runs": int(stuck.sum()),
            "T1_stuck": float(np.mean(np.abs(e[stuck]) <= 0.15)) if stuck.any() else None,
            "T2_spearman_median": float(np.nanmedian(rho)), "T2_spearman_p10": float(np.nanquantile(rho, 0.1)),
            "T3_sign": right / max(big, 1), "T3_pairs": big, "mean_regret": float(np.mean(regret)),
            "count_rel_mae": float(sum(p["count"].sum() for p in per.values()) / sum(p["count_of"].sum() for p in per.values())),
            "T6_conservation": max(p["gap"] for p in per.values())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="validation")
    p.add_argument("--model", default="none")
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    jax.config.update("jax_compilation_cache_dir", "data/jax_cache")
    members = [None] if a.model == "none" else [m for f in a.model.split(",") for m in closure.load(f)]
    per = evaluate(f"cases-{a.split}", members)
    out = {"split": a.split, "model": a.model, "windows": {w: summary(per, w) for w in WINDOWS},
           "networks": {k: summary({k: v}) for k, v in per.items()}}
    s = out["windows"]["15-45"]
    print(a.model, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
    if a.record:
        from ripple_lab.provenance import code_version

        out["code"] = code_version()
        path = Path("results/e3") / f"{a.split}_{'unlearned' if a.model == 'none' else 'learned'}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
        print("wrote", path)


if __name__ == "__main__":
    main()
