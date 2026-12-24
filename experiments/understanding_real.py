"""E7, the test on days near a jam (docs/understanding-plan.md, section 12).

    python -m experiments.understanding_real --half 1 --record
    python -m experiments.understanding_real --check crossed --record   # each belief with the other's version
    python -m experiments.understanding_real --check calm --record      # days not near a jam: harm?

The same planner told the truth and with its usual belief, each with the repairs
that suit it best, against no control and the reflex."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments import understanding as un
from experiments import understanding_edge as ue

HALF = {1: range(76, 88), 2: range(88, 100)}  # days; the screened ones among them
VERSION = {"truth": "waiting counts, sure", "usual belief": "waiting counts"}  # keys of understanding_edge.REPAIRS


def job(a):
    city, name, seed = a
    import jax

    from ripple_lab import days as dy
    from ripple_lab import supervisor as sv
    from ripple_lab import world_fast as wf

    jax.config.update("jax_compilation_cache_dir", "data/jax_cache")
    d, w = ue.district(name, city), np.load(un.MIXED)["weights"]
    day = ue.draw(d, seed)
    one, own = np.ones((1, d.n, dy.PERIODS), np.float32), np.ascontiguousarray(d.r.od * day.split, np.float32)
    rows = []
    for label, c, p in (("nothing", sv.Nothing(d), None), ("reflex", sv.LocalRule(d, w), w[None])):
        seen = {f"foreseen_{k}": float(wf.rollout({**pre, "od": own}, d.arrivals(day.level)[None], (one, day.open_[None], 0 * one, 0 * one),
                                                  policy=p, start=sv.START, threads=1)[0].sum()) for k, pre in (("told", d.truth()), ("usual", d.pre))}
        rows.append({"city": city, "district": name, "day": seed, "controller": label, "J": sv.drive(d, day, c, seed=seed).J, **seen})
    for belief, version in VERSION.items():
        r = ue.job((city, name, seed, version, belief, ue.REPAIRS[version]))
        rows.append({"city": city, "district": name, "day": seed, "controller": belief, "J": r["J"], "holds": r["holds"]})
    return rows


def judge(rows, draws=10_000, level=0.95) -> dict:
    """The conditions of section 12. Districts are resampled, then their days; a
    drawn day counts in every city where it is near a jam."""
    J, told = {}, {}
    for r in rows:
        J.setdefault((r["city"], r["district"], r["day"]), {})[r["controller"]] = r
    for c in sorted({k[0] for k in J}):
        miss = [np.median([abs(x[q]["foreseen_told"] / x[q]["J"] - 1) for k, x in J.items() if k[0] == c]) for q in ("nothing", "reflex")]
        off = [sum(abs(x[q][f"foreseen_{b}"] - x[q]["J"]) for k, x in J.items() if k[0] == c for q in ("nothing", "reflex")) for b in ("told", "usual")]
        told[c] = {"median error, nothing": float(miss[0]), "median error, reflex": float(miss[1]), "misses less than the usual belief": bool(off[0] < off[1]),
                   "true": bool(max(miss) <= 0.02 and off[0] < off[1])}
    cities = [c for c in told if told[c]["true"]]
    if len(cities) < 3:
        return {"told": told, "pass": None}
    keys = [k for k in J if k[0] in cities]
    x = {c: np.array([J[k][c]["J"] for k in keys]) for c in un.MAIN}
    city, of, day = (np.array([k[q] for k in keys]) for q in range(3))
    names, rng = sorted(set(of)), np.random.default_rng(0)
    by = []  # per district: controllers x days, summed over the cities
    for n in names:
        days = sorted(set(day[of == n]))
        by.append(np.array([[x[c][(of == n) & (day == q)].sum() for q in days] for c in un.MAIN]))
    picks = [[by[i][:, rng.integers(0, by[i].shape[1], by[i].shape[1])].sum(1) for i in rng.integers(0, len(by), len(by))] for _ in range(draws)]
    total = np.array([np.sum(p, 0) for p in picks])  # draws x controllers
    at = {c: i for i, c in enumerate(un.MAIN)}

    def less(a, b, keep=slice(None)):
        return float(x[a][keep].sum() / x[b][keep].sum() - 1)

    def span(a, b):
        return [float(q) for q in np.quantile(total[:, at[a]] / total[:, at[b]] - 1, ((1 - level) / 2, (1 + level) / 2))]

    gap = {n: less("truth", "usual belief", of != n) for n in names}
    without = {c: less("truth", "usual belief", city != c) for c in cities}
    gain, ci = less("truth", "usual belief"), span("truth", "usual belief")
    n, c = max(gap, key=gap.get), max(without, key=without.get)
    best = np.min([x[k] for k in un.MAIN], axis=0)
    out = {"days": len(keys), "cities": cities, "told": told, "level": level, "truth against usual belief": [gain, ci],
           "truth against reflex": [less("truth", "reflex"), span("truth", "reflex")],
           "usual belief against reflex": [less("usual belief", "reflex"), span("usual belief", "reflex")],
           **{f"{k} against nothing": [less(k, "nothing"), span(k, "nothing")] for k in un.MAIN[1:]},
           "least gain with one district left out": [n, gap[n]], "least gain with one city left out": [c, without[c]],
           "per city": {q: {"days": int((city == q).sum()), **{k: less(k, "nothing", city == q) for k in un.MAIN[1:]},
                            "truth against usual belief": less("truth", "usual belief", city == q)} for q in cities},
           "days over 10% worse than nothing": {k: int((x[k] > 1.1 * x["nothing"]).sum()) for k in un.MAIN[1:]},
           "days over 10% above the best": {k: int((x[k] > 1.1 * best).sum()) for k in un.MAIN},
           "days better, worse by over 1%": [int((x["truth"] < 0.99 * x["usual belief"]).sum()), int((x["truth"] > 1.01 * x["usual belief"]).sum())],
           "Q1": gain <= -0.03, "Q2": ci[1] < 0, "Q3": less("truth", "reflex") <= 0, "Q4": gap[n] < 0 and without[c] < 0}
    out["pass"] = all(out[f"Q{k}"] for k in range(1, 5))
    return out


def simple(rows, pairs):
    """Total time of one planner under another over the same days, with a 95% interval by district."""
    J = {}
    for r in rows:
        J.setdefault(r["controller"], {})[(r["city"], r["district"], r["day"])] = r["J"]
    keys = sorted(J["nothing"])
    of, rng = np.array([k[1] for k in keys]), np.random.default_rng(0)
    where = [np.flatnonzero(of == n) for n in sorted(set(of))]
    draws = [np.concatenate([where[i] for i in rng.integers(0, len(where), len(where))]) for _ in range(4000)]
    x = {c: np.array([v[k] for k in keys]) for c, v in J.items()}
    out = {f"{a} against {b}": [float(x[a].sum() / x[b].sum() - 1), [float(q) for q in np.quantile([x[a][p].sum() / x[b][p].sum() - 1 for p in draws], (0.025, 0.975))]]
           for a, b in pairs}
    return {"days": len(keys), **out, "days over 10% worse than nothing": {c: int((v > 1.1 * x["nothing"]).sum()) for c, v in x.items()}}


def cross(a):
    city, name, seed = a
    return [{"city": city, "district": name, "day": seed, "controller": f"{b}, {v}", "J": ue.job((city, name, seed, v, b, ue.REPAIRS[v]))["J"]}
            for b, v in (("truth", VERSION["usual belief"]), ("usual belief", VERSION["truth"]))]


def check(what, per_city, workers):
    screen = json.loads((un.OUT / "edge_screen.json").read_text(encoding="utf-8"))["all"]
    days = ue.pick([x for x in screen if x[2] % 100 in HALF[1]], what == "crossed", per_city)
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for x in ex.map(cross if what == "crossed" else job, days) for r in x]
    if what == "crossed":
        mine = {tuple(k) for k in days}
        rows += [r for r in json.loads((un.OUT / "real_half1.json").read_text(encoding="utf-8"))["rows"] if (r["city"], r["district"], r["day"]) in mine]
        pairs = [("truth", "usual belief"), ("truth", "usual belief, " + VERSION["truth"]), ("truth, " + VERSION["usual belief"], "usual belief"),
                 ("truth, " + VERSION["usual belief"], "truth"), ("usual belief, " + VERSION["truth"], "usual belief")]
    else:
        pairs = [("truth", "nothing"), ("truth", "usual belief"), ("truth", "reflex"), ("usual belief", "nothing"), ("reflex", "nothing")]
    return {"verdict": simple(rows, pairs), "rows": rows}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--half", type=int, choices=list(HALF))
    p.add_argument("--check", choices=["crossed", "calm"])
    p.add_argument("--per-city", type=int, default=50)
    p.add_argument("--level", type=float, default=0.95)
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    t0 = time.time()
    if a.check:
        res = check(a.check, a.per_city, a.workers)
        for k, v in res["verdict"].items():
            print(k, json.dumps(v), flush=True)
        print(f"{time.time() - t0:.0f} s")
        if a.record:
            un.save(f"real_{a.check}", {"versions": VERSION, **res})
        return
    found = json.loads((un.OUT / "edge_screen.json").read_text(encoding="utf-8"))["days"]
    jobs = [tuple(x[:3]) for x in found if x[2] % 100 in HALF[a.half]]
    log = Path(f"data/rule/real_half{a.half}.jsonl")  # what is done so far, should the run break off
    rows = []
    with ProcessPoolExecutor(a.workers) as ex, log.open("w", encoding="utf-8") as f:
        for i, new in enumerate(ex.map(job, jobs), 1):
            rows += new
            f.write(json.dumps(new) + "\n")
            f.flush()
            if i % 50 == 0:
                print(f"{i} of {len(jobs)} days, {time.time() - t0:.0f} s", flush=True)
    verdict = judge(rows, level=a.level)
    for k, v in verdict.items():
        print(k, json.dumps(v), flush=True)
    if a.record:
        un.save(f"real_half{a.half}", {"versions": VERSION, "verdict": verdict, "rows": rows})


if __name__ == "__main__":
    main()
