"""E7, days at the edge of a jam (docs/understanding-plan.md, sections 11 and 12).

    python -m experiments.understanding_edge traps --record    # repairs of the planner, on days already used
    python -m experiments.understanding_edge calm --record     # the chosen repair on days that are not at the edge
    python -m experiments.understanding_edge screen --record   # new days at the edge; no planner runs"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from experiments import e4
from experiments import understanding as un

EDGE = 2.0  # times the free-flow time
MORE = (1.0, 1.1, 1.2)  # demand
USED = range(64, 76)  # days of steps 1 and 1b
NEW = range(76, 100)  # days no run has used
REPAIRS = {  # what each changes in the planner; all of them carry the repaired memory of the rule
    "memory": {},
    "waiting counts": dict(risk="cost"),
    "sure of the physics": dict(doubt=0.0),
    "waiting counts, sure": dict(risk="cost", doubt=0.0),
    "waiting counts, more guesses in the search": dict(risk="cost", screen_days=6),
}


def names():
    from ripple_lab import osm

    return [(n, e4.SEEDS[s] + 100 * i) for s in ("train", "validation") for i, n in enumerate(k for k, x in osm.districts().items() if x["split"] == s)]


def district(name, city):
    from ripple_lab import supervisor as sv

    warnings.filterwarnings("ignore")
    return sv.District(name, **un.CITIES[city])


def draw(d, seed):
    from ripple_lab import days as dy

    return dy.draw(np.random.default_rng(seed), d.net, d.r.od, e4.LEVEL, e4.INCIDENT)


def edge(d, day, w) -> float:
    """How near the day is to a jam, before any planner sees it: the largest total time the
    predictor, told all, foresees with up to 20% more demand, without control and with the
    rule, over the free-flow time of the same vehicles (from 30% of the demand)."""
    from ripple_lab import days as dy
    from ripple_lab import supervisor as sv
    from ripple_lab import world_fast as wf

    pre = {**d.truth(), "od": np.ascontiguousarray(d.r.od * day.split, np.float32)}
    one = np.ones((1, d.n, dy.PERIODS), np.float32)
    J = lambda m, p=None: float(wf.rollout(pre, d.arrivals(m * day.level)[None], (one, day.open_[None], 0 * one, 0 * one),  # noqa: E731
                                           policy=p, start=sv.START, threads=1)[0].sum()) / m
    return max(J(m, p) for m in MORE for p in (None, w[None])) / J(0.3)


def look(a):
    name, city, seeds = a
    d, w = district(name, city), np.load(un.MIXED)["weights"]
    return [(city, name, s, edge(d, draw(d, s), w)) for s in seeds]


def screen(days, workers):
    jobs = [(n, c, [first + q for q in days]) for c in un.CITIES for n, first in names()]
    with ProcessPoolExecutor(workers) as ex:
        return [x for y in ex.map(look, jobs) for x in y]


def job(a):
    city, name, seed, label, belief, change = a
    import jax

    from ripple_lab import supervisor as sv

    jax.config.update("jax_compilation_cache_dir", "data/jax_cache")
    change = dict(change)
    d, w = district(name, city), np.load(un.MIXED)["weights"]
    day = draw(d, seed)
    know = sv.Knowledge(d, day, seed=seed, told=belief == "truth", doubt=change.pop("doubt", 0.2))
    o = sv.drive(d, day, sv.Supervisor(d, know, un.OPEN, w, seed, threads=1, **change), seed=seed)
    return {"city": city, "district": name, "day": seed, "planner": label, "belief": belief, "J": o.J, "holds": sum(not x["actions"] for x in o.log)}


def before():
    """Total times of steps 1 and 1b: {(city, district, day): {controller: J}}."""
    out = {}
    for f in ("step1", "step1b"):
        for c in un.CITIES:
            for r in json.loads((un.OUT / f"{f}_{c}.json").read_text(encoding="utf-8"))["rows"]:
                out.setdefault((c, r["district"], r["day"]), {})[r["controller"]] = r["J"]
    return out


def compare(rows, old, base="nothing"):
    """Total time of every planner over the same days, against no control and against the planner before."""
    keys = sorted({(r["city"], r["district"], r["day"]) for r in rows})
    J = {}
    for r in rows:
        J.setdefault(f"{r['planner']}, {r['belief']}", {})[(r["city"], r["district"], r["day"])] = r["J"]
    J.update({f"before: {c}": {k: old[k][c] for k in keys} for c in un.MAIN})
    zero = np.array([old[k][base] for k in keys])
    best = np.min([[old[k][c] for k in keys] for c in un.MAIN], axis=0)
    of, rng, out = np.array([k[1] for k in keys]), np.random.default_rng(0), {}
    where = [np.flatnonzero(of == n) for n in sorted(set(of))]
    draws = [np.concatenate([rng.choice(where[i], len(where[i])) for i in rng.integers(0, len(where), len(where))]) for _ in range(2000)]
    was = np.array([old[k]["truth"] for k in keys])
    for name, x in J.items():
        v = np.array([x[k] for k in keys])
        out[name] = {"days": len(keys), "against nothing": float(v.sum() / zero.sum() - 1), "against the truth before": float(v.sum() / was.sum() - 1),
                     "interval": [float(q) for q in np.quantile([v[p].sum() / was[p].sum() - 1 for p in draws], (0.025, 0.975))],
                     "per city, against nothing": {c: float(v[m].sum() / zero[m].sum() - 1) for c in un.CITIES for m in [np.array([k[0] == c for k in keys])]},
                     "days over 10% worse than nothing": int((v > 1.1 * zero).sum()), "days over 10% above the best before": int((v > 1.1 * best).sum())}
    return out


def pick(found, near, per_city, seed=0):
    """The same number of days from every city, drawn without looking at any controller."""
    rng, out = np.random.default_rng(seed), []
    for c in un.CITIES:
        days = [x[:3] for x in found if x[0] == c and (x[3] > EDGE) == near]
        out += [days[i] for i in sorted(rng.choice(len(days), per_city, replace=False))]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["traps", "calm", "screen"])
    p.add_argument("--repair", default="", help="calm: the repair to try")
    p.add_argument("--belief", default="truth")
    p.add_argument("--per-city", type=int, default=25)
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    t0 = time.time()
    found = screen(NEW if a.what == "screen" else USED, a.workers)
    if a.what == "screen":
        res = {"edge": EDGE, "candidates": len(found), "days": [x for x in found if x[3] > EDGE], "all": found}
        for c in un.CITIES:
            of = [x for x in res["days"] if x[0] == c]
            print(c, len(of), "days in", len({x[1] for x in of}), "districts")
    else:
        repairs = {k: v for k, v in REPAIRS.items() if not a.repair or k in a.repair.split(";")}
        jobs = [(*k, n, b, v) for k in pick(found, a.what == "traps", a.per_city) for n, v in repairs.items() for b in a.belief.split(",")]
        with ProcessPoolExecutor(a.workers) as ex:
            rows = list(ex.map(job, jobs))
        res = {"verdict": compare(rows, before()), "rows": rows}
        for k, v in res["verdict"].items():
            print(k, json.dumps(v), flush=True)
    print(f"{time.time() - t0:.0f} s")
    if a.record:
        un.save(f"edge_{a.what}" + ("" if a.belief == "truth" else "_" + a.belief.replace(",", "_").replace(" ", "_")), res)


if __name__ == "__main__":
    main()
