"""E3 (docs/e3-world-model.md): the world model against UNsim on evaluation
cases it was not trained on.

    python -m experiments.e3 --split validation --model none
    python -m experiments.e3 --split validation --model data/world_models/seed0.npz
    python -m experiments.e3 --split held-out --model none --yardstick --record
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
    """For each member (a closure, or None for no learning): vehicles on links,
    waiting, time spent per minute, conservation error, cumulative departures."""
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
            end, on, queue, spent, _, left = wm.rollout(g, r, arrivals, setting, correct, w=w)
            up, dn = end.core.up[-1], end.core.dn[-1]
            total = jnp.sum(arrivals)
            entered = jnp.sum(jnp.where(g.origin >= 0, up, 0.0))
            gone = jnp.sum(jnp.where(g.exit, dn, 0.0))
            gap = jnp.maximum(jnp.abs(entered + jnp.sum(queue[-1]) - total), jnp.abs(entered - gone - jnp.sum(on[-1])))
            return on, queue, spent, gap / total, left
        _cache[key] = jax.jit(jax.vmap(one, in_axes=(None, None, None, None) + (0,) * 5))
    return _cache[key]


def spearman(a, b):
    from scipy.stats import rankdata

    a, b = rankdata(a), rankdata(b)
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else np.nan


def scores(t: data.Truth, point, spread_of, bands: dict) -> dict:
    """T5: is the truth inside the 90% intervals, for J (minutes 15-45) and
    for link counts at every minute 15-45? Half-width = q x (spread of the
    trained corrections around the prediction + floor)."""
    n = t.on.shape[2]
    out = {}
    J = point[2][:, 15:45].sum(1)
    sJ = np.std([m[2][:, 15:45].sum(1) - J for m in spread_of], axis=0)
    eJ = np.abs(J - (t.tts[:, 45] - t.tts[:, 15])) / (sJ + bands["floor_J"] * J)
    on = point[0][:, 14:45, :n]
    s = np.sqrt(np.mean([(m[0][:, 14:45, :n] - on) ** 2 for m in spread_of], axis=0))
    e = np.abs(on - t.on[:, 14:45]) / (s + bands["floor_count"])
    out["J_score"], out["count_score"] = eJ, np.quantile(e, np.linspace(0, 1, 2001))
    out["J_width"], out["count_width"] = (sJ + bands["floor_J"] * J) / J, float((s + bands["floor_count"]).mean())
    if "q_J" in bands:
        out["J_inside"], out["count_inside"] = eJ <= bands["q_J"], float(np.mean(e <= bands["q_count"]))
    return out


def evaluate(folder: str, members, names=None, spread_of=(), bands=None) -> dict:
    """The declared metrics over every case of a folder."""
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
        if len(spread_of):
            row["bands"] = scores(t, pred[0], predict(t, spread_of), bands)
        per[name] = row
    return per


def coverage(per: dict) -> dict:
    b = [p["bands"] for p in per.values()]
    return {"T5_J_inside": float(np.mean(np.concatenate([x["J_inside"] for x in b]))),
            "T5_J_mean_half_width": None if not b else float(np.mean(np.concatenate([x["J_width"] for x in b]))),
            "T5_count_inside": float(np.mean([x["count_inside"] for x in b]))}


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


def uxsim_job(a):
    """UXsim on one do-nothing run: (vehicles on links, vehicles left) at each minute."""
    from ripple_lab.engine_uxsim import UxsimEngine

    name, level = a
    u = UxsimEngine(data.scenario(name), deltan=5, demand_dt_s=5.0, ignore_capacity_drop=True, horizon_s=3600)
    rows = {o: np.repeat(level[k], 60)[:u.e.tsize] for k, o in enumerate(u.e.origin_nodes)}
    u.od = [(o, d, rate * rows[o]) for o, d, rate in u.od]
    u._platoons = u._make_platoons()
    r = u.run_plain()
    at = np.minimum(np.round(np.arange(1, 61) * 60 / u.dt).astype(int), r.arr.shape[1] - 1)
    return (r.arr - r.dep)[:, at].T, r.dep[:, at].T


def yardstick(folder: str, workers: int = 14) -> dict:
    """T4: link counts and travel times on do-nothing runs without an incident
    (UXsim has no counterpart to a partly blocked link under route choice):
    the world model against UNsim, and UXsim against UNsim."""
    from concurrent.futures import ProcessPoolExecutor

    err = {k: [0.0, 0.0] for k in ("model_count", "uxsim_count", "model_time", "uxsim_time")}
    J = {"model": [], "uxsim": []}
    jobs, keep = [], []
    for name in data.names(folder):
        t = data.load(folder, name)
        rows = [i for i, x in enumerate(t.notes) if not x["levers"] and not x["incident"]]
        level = np.load(data.DATA / folder / f"{name}.npz")["set_level"]
        jobs += [(name, level[i]) for i in rows]
        p = predict(t, [None])[0]
        n = t.on.shape[2]
        keep += [((t.on[i], t.dep[i][1:]), (p[0][i][:, :n], p[4][i][:, :n])) for i in rows]
    with ProcessPoolExecutor(workers) as ex:
        others = list(ex.map(uxsim_job, jobs))
    for (true, model), ux in zip(keep, others):
        w = slice(14, 45)
        time = lambda x: x[0][w].sum(0) / np.maximum(x[1][44] - x[1][14], 1e-9)  # noqa: E731  minutes per vehicle
        used = (true[1][44] - true[1][14] >= 10)
        for who, x in (("model", model), ("uxsim", ux)):
            err[f"{who}_count"][0] += np.abs(x[0][w] - true[0][w]).sum()
            err[f"{who}_count"][1] += true[0][w].sum()
            ok = used & (x[1][44] - x[1][14] >= 1)
            err[f"{who}_time"][0] += np.abs(time(x) - time(true))[ok].sum()
            err[f"{who}_time"][1] += time(true)[ok].sum()
            J[who].append(abs(x[0][w].sum() / true[0][w].sum() - 1))
    out = {k: float(a / b) for k, (a, b) in err.items()}
    return {"runs": len(jobs), **out, "model_time_on_links_median_err": float(np.median(J["model"])),
            "uxsim_time_on_links_median_err": float(np.median(J["uxsim"]))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="validation")
    p.add_argument("--model", default="none")
    p.add_argument("--yardstick", action="store_true")
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    jax.config.update("jax_compilation_cache_dir", "data/jax_cache")
    members = [None] if a.model == "none" else [m for f in a.model.split(",") for m in closure.load(f)]
    bands = json.load(open("models/world_model_bands.json"))
    spread = [closure.load(f)[0] for f in bands["members"]] if a.model == "none" else []
    per = evaluate(f"cases-{a.split}", members, spread_of=spread, bands=bands)
    out = {"split": a.split, "model": a.model, "windows": {w: summary(per, w) for w in WINDOWS},
           "networks": {k: summary({k: v}) for k, v in per.items()}}
    s = out["windows"]["15-45"]
    if spread:
        s.update(coverage(per))
    if a.yardstick:
        out["T4"] = yardstick(f"cases-{a.split}")
        print("T4", {k: round(v, 4) for k, v in out["T4"].items()})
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
