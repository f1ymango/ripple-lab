"""E7: does understanding a city improve its flow? (docs/understanding-plan.md)

Step 1, no learning: the planner told what a city hides, against the same
planner with the usual belief and against the reflex rule.

    python -m experiments.understanding step1 --city A --record"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")

import numpy as np

from experiments import e4

CITIES = {"A": dict(switch=0.1), "B": dict(follow=0.2), "C": dict(drop=0.3), "D": dict(major=0.95)}
MIXED = Path("models/local_policy_mixed.npz")
FIRST, DAYS = 64, 4  # days no run has used
LEVEL = 0.9875  # four cities, four chances
MAIN = ("nothing", "reflex", "usual belief", "truth")
ALONE = ("usual belief, no rule", "truth, no rule")
OPEN = ("gate", "speed", "lane", "advice")  # no closures: drivers who keep their way would wait at one


def job(a):
    name, seed, hides = a
    import jax

    from ripple_lab import days as dy
    from ripple_lab import supervisor as sv
    from ripple_lab import world_fast as wf

    warnings.filterwarnings("ignore")
    jax.config.update("jax_compilation_cache_dir", "data/jax_cache")
    d, w = sv.District(name, **hides), np.load(MIXED)["weights"]
    day = dy.draw(np.random.default_rng(seed), d.net, d.r.od, e4.LEVEL, e4.INCIDENT)
    one = np.ones((1, d.n, dy.PERIODS), np.float32)
    own = np.ascontiguousarray(d.r.od * day.split, np.float32)
    foreseen = {(c, k): float(wf.rollout({**pre, "od": own}, d.arrivals(day.level)[None], (one, day.open_[None], 0 * one, 0 * one),
                                         policy=p, start=sv.START, threads=1)[0].sum())
                for k, pre in (("told", d.truth()), ("usual", d.pre)) for c, p in (("nothing", None), ("reflex", w[None]))}
    rows = []
    for label in MAIN + ALONE:
        if label == "nothing":
            c = sv.Nothing(d)
        elif label == "reflex":
            c = sv.LocalRule(d, w)
        else:
            know = sv.Knowledge(d, day, seed=seed, told=label.startswith("truth"))
            c = sv.Supervisor(d, know, OPEN, None if "no rule" in label else w, seed, threads=1)
        o = sv.drive(d, day, c, seed=seed)
        rows.append({"district": name, "day": seed, "controller": label, "option": 0, "J": o.J, "slower_crossing": o.slower, "left": o.left,
                     "line": np.round(o.line, 1).tolist(), "most_shut": 0, "holds": sum(x["hold"] for x in o.log), "decisions": len(o.log),
                     "levers": [[x[0] for x in y["actions"]] for y in o.log], "incident": bool(day.note["incident"]),
                     **{f"foreseen_{k}": v for (c_, k), v in foreseen.items() if c_ == label}})
    return rows


def judge(J, days, draws) -> dict:
    """The conditions of the plan's section 7 for one city."""
    x = {c: np.array([J[c][k]["J"] for k in days]) for c in J}
    of = np.array([k[0] for k in days])
    less = lambda a, b, m=slice(None): float(x[a][m].sum() / x[b][m].sum() - 1)  # noqa: E731
    span = lambda a, b: [float(q) for q in np.quantile([less(a, b, p) for p in draws], ((1 - LEVEL) / 2, (1 + LEVEL) / 2))]  # noqa: E731
    out = {}
    for c in ("nothing", "reflex"):
        told, usual = (np.array([J[c][k][f"foreseen_{b}"] for k in days]) for b in ("told", "usual"))
        out[f"foresight, {c}"] = {b: {"median_error": float(np.median(np.abs(v / x[c] - 1))), "total_miss": float(np.abs(v - x[c]).sum() / x[c].sum())}
                                  for b, v in (("told", told), ("usual", usual))}
    miss = {b: sum(np.abs(np.array([J[c][k][f"foreseen_{b}"] for k in days]) - x[c]).sum() for c in ("nothing", "reflex")) for b in ("told", "usual")}
    fair = bool(all(out[f"foresight, {c}"]["told"]["median_error"] <= 0.02 for c in ("nothing", "reflex")) and miss["told"] < miss["usual"])
    gain, ci = less("truth", "usual belief"), span("truth", "usual belief")
    without = {n: less("truth", "usual belief", of != n) for n in sorted(set(of))}
    worst = max(without, key=without.get)
    out.update({"truth_was_told": fair, "truth against usual belief": [gain, ci], "truth against reflex": [less("truth", "reflex"), span("truth", "reflex")],
                "usual belief against reflex": [less("usual belief", "reflex"), span("usual belief", "reflex")],
                "no rule: truth against usual belief": [less(ALONE[1], ALONE[0]), span(ALONE[1], ALONE[0])],
                "least gain with one district left out": [worst, without[worst]],
                "P1": gain <= -0.03, "P2": ci[1] < 0, "P3": less("truth", "reflex") <= 0, "P4": without[worst] < 0})
    out["pass"] = fair and all(out[f"P{k}"] for k in range(1, 5))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["step1"])
    p.add_argument("--city", default="A,B,C,D")
    p.add_argument("--first", type=int, default=FIRST)
    p.add_argument("--days", type=int, default=DAYS)
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    from ripple_lab import osm

    names = {s: [k for k, x in osm.districts().items() if x["split"] == s] for s in ("train", "validation")}
    size = {k: len(osm.district(k)["link"]) for s in names for k in names[s]}
    for city in a.city.split(","):
        t0 = time.time()
        jobs = [(n, e4.SEEDS[s] + 100 * i + q, CITIES[city]) for s in names for i, n in enumerate(names[s]) for q in range(a.first, a.first + a.days)]
        jobs.sort(key=lambda j: -size[j[0]])
        with ProcessPoolExecutor(a.workers) as ex:
            rows = [r for x in ex.map(job, jobs) for r in x]
        t, J, days, draws = e4.table(rows)
        print(f"== city {city} {CITIES[city]}: {sum(J['nothing'][k]['J'] for k in days):.0f} veh-h without control, {time.time() - t0:.0f} s", flush=True)
        e4.show(t)
        verdict = judge(J, days, draws)
        for k, v in verdict.items():
            print(" ", k, v, flush=True)
        if a.record:
            from ripple_lab.provenance import code_version

            path = Path("results/understanding") / f"step1_{city}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"code": code_version(), "city": city, "hides": CITIES[city], "first": a.first, "verdict": verdict, "table": t,
                                        "rows": rows}, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
