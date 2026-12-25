"""E7, step 3 rehearsed: the planner acts on what was learned by watching (docs/understanding-plan.md).

    python -m experiments.understanding_learned --split validation --record
    python -m experiments.understanding_learned --calm --record   # days not near a jam, with the beliefs already learned
    python -m experiments.understanding_learned --mixed --record  # new cities that hide several behaviours at once

Every city is watched for some days with random trials, and a belief is formed
(experiments/watching.py). The planner then drives the days near a jam that the
test of section 12 drove (its half 1), told

- *learned*: the belief learned in this very city,
- *learned elsewhere*: the one learned in the same streets when they hid something else: the
  same method, the same confidence, the wrong understanding.

No control, the reflex, the usual belief and the truth are taken from that test's record."""

from __future__ import annotations

import argparse
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments import understanding as un
from experiments import understanding_edge as ue
from experiments import understanding_real as ur

ELSE = {"A": "B", "B": "C", "C": "D", "D": "A"}  # whose belief stands in as the wrong one


def study(a):
    """Watch one city and form the beliefs; the days watched are drawn apart from all others."""
    city, name, watched, nets = a
    import jax

    from ripple_lab import learned_belief as lb
    from ripple_lab import watching as wa

    warnings.filterwarnings("ignore")
    jax.config.update("jax_compilation_cache_dir", "data/jax_cache")
    d = ue.district(name, city)
    rng = np.random.default_rng([33, sorted(un.CITIES).index(city), *name.encode()])
    rec, *_ = wa.watch(d, rng, watched)
    held = lb.learned(lb.read(nets) if nets else None, d, rec, watched, rng)
    return (city, name), {k: ([float(x) for x in b], None if r is None else [float(x) for x in r]) for k, (b, r) in held.items()}


def job(a):
    city, name, seed, label, belief, right = a
    import jax

    from ripple_lab import supervisor as sv
    from ripple_lab import watching as wa

    jax.config.update("jax_compilation_cache_dir", "data/jax_cache")
    d, w = ue.district(name, city), np.load(un.MIXED)["weights"]
    day, change = ue.draw(d, seed), dict(ue.REPAIRS[ur.VERSION["truth"]])
    know = sv.Knowledge(d, day, seed=seed, doubt=change.pop("doubt"))
    know.pre = wa.believed(d, *belief, right)
    know.nets = [know.pre] * know.days
    o = sv.drive(d, day, sv.Supervisor(d, know, un.OPEN, w, seed, threads=1, **change), seed=seed)
    return {"city": city, "district": name, "day": seed, "controller": label, "J": o.J, "holds": sum(not x["actions"] for x in o.log)}


def calm(workers) -> dict:
    """The calm days of section 13: does acting on the learned belief do harm there?"""
    old = json.loads((un.OUT / "real_calm.json").read_text(encoding="utf-8"))["rows"]
    held = {(b["city"], b["district"]): b["watched"] for s in ("validation", "train")
            for b in json.loads((un.OUT / f"learned_{s}.json").read_text(encoding="utf-8"))["beliefs"]}
    days = sorted({(r["city"], r["district"], r["day"]) for r in old})
    if missing := {k[:2] for k in days} - set(held):
        with ProcessPoolExecutor(workers) as ex:  # cities without a day near a jam were not watched before
            held.update({k: v["watched"] for k, v in ex.map(study, [(*k, 24, "") for k in sorted(missing)])})
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(job, [(*k, "learned", *held[k[:2]]) for k in days]))
    return {"verdict": ur.simple(old + rows, [("learned", "nothing"), ("learned", "usual belief"), ("learned", "truth"), ("learned", "reflex")]), "rows": rows}


def study_mixed(a):
    """A new city with all four behaviours drawn at random: what is learned by watching it, and its first days near a jam."""
    name, q, i, watched, wanted = a
    import jax

    from ripple_lab import learned_belief as lb
    from ripple_lab import watching as wa

    jax.config.update("jax_compilation_cache_dir", "data/jax_cache")
    rng = np.random.default_rng([44, q, i])
    h = wa.draw_hidden(rng)
    d, w = wa.city_of(name, h), np.load(un.MIXED)["weights"]
    rec, *_ = wa.watch(d, rng, watched)
    belief, right = lb.learned(None, d, rec, watched, rng)["watched"]
    first = 10_000_000 + 1000 * (100 * q + i)  # no other run uses such days
    near = [s for s in range(first, first + 24) if ue.edge(d, ue.draw(d, s), w) > ue.EDGE][:wanted]
    return name, tuple(h), ([float(x) for x in belief], [float(x) for x in right]), near


def drive_mixed(a):
    name, h, held, seed, label = a
    import jax

    from ripple_lab import supervisor as sv
    from ripple_lab import watching as wa
    from ripple_lab.rollout import right_of_way

    jax.config.update("jax_compilation_cache_dir", "data/jax_cache")
    h = wa.Hidden(*h)
    d, w = wa.city_of(name, h), np.load(un.MIXED)["weights"]
    day = ue.draw(d, seed)
    if label in ("nothing", "reflex"):
        J = sv.drive(d, day, sv.Nothing(d) if label == "nothing" else sv.LocalRule(d, w), seed=seed).J
    else:
        change = dict(ue.REPAIRS[ur.VERSION["usual belief" if label == "usual belief" else "truth"]])
        know = sv.Knowledge(d, day, seed=seed, doubt=change.pop("doubt", 0.2))
        if label != "usual belief":
            dials, right = held if label == "learned" else (h[:3], right_of_way(d.sc, h.major))
            know.pre = wa.believed(d, *dials, right)
            know.nets = [know.pre] * know.days
        J = sv.drive(d, day, sv.Supervisor(d, know, un.OPEN, w, seed, threads=1, **change), seed=seed).J
    return {"city": "mixed", "district": name, "day": seed, "controller": label, "J": J}


def mixed(workers, each=4, wanted=4) -> dict:
    from ripple_lab import osm

    names = [k for k, x in osm.districts().items() if x["split"] == "validation"]
    with ProcessPoolExecutor(workers) as ex:
        cities = list(ex.map(study_mixed, [(n, q, i, 24, wanted) for q in range(each) for i, n in enumerate(names)]))
        print(f"{len(cities)} cities, {sum(len(c[3]) for c in cities)} days near a jam", flush=True)
        jobs = [(n, h, held, s, k) for n, h, held, near in cities for s in near for k in ("learned", "truth", "usual belief", "reflex", "nothing")]
        rows = list(ex.map(drive_mixed, jobs))
    pairs = [("learned", "usual belief"), ("learned", "truth"), ("truth", "usual belief"), ("learned", "reflex"), ("learned", "nothing"), ("usual belief", "nothing"), ("truth", "nothing"), ("reflex", "nothing")]
    return {"verdict": ur.simple(rows, pairs), "cities": [{"district": n, "hidden": h, "learned": held, "days": near} for n, h, held, near in cities], "rows": rows}


def main():
    from ripple_lab import osm

    p = argparse.ArgumentParser()
    p.add_argument("--split", default="validation")
    p.add_argument("--watched", type=int, default=24)
    p.add_argument("--nets", default="", help="the networks, for the kinds that need them")
    p.add_argument("--kind", default="watched", help="which of the beliefs drives")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--days", type=int, default=0, help="at most so many days, for a trial")
    p.add_argument("--calm", action="store_true")
    p.add_argument("--mixed", action="store_true")
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    if a.calm or a.mixed:
        t0 = time.time()
        out = calm(a.workers) if a.calm else mixed(a.workers)
        for k, v in out["verdict"].items():
            print(k, json.dumps(v), flush=True)
        print(f"{time.time() - t0:.0f} s")
        if a.record:
            un.save("learned_calm" if a.calm else "learned_mixed", out)
        return
    t0, split = time.time(), {k: x["split"] for k, x in osm.districts().items()}
    old = [r for r in json.loads((un.OUT / "real_half1.json").read_text(encoding="utf-8"))["rows"] if split[r["district"]] == a.split]
    days = sorted({(r["city"], r["district"], r["day"]) for r in old})
    if a.days:
        days = [days[i] for i in np.random.default_rng(0).permutation(len(days))[: a.days]]
        old = [r for r in old if (r["city"], r["district"], r["day"]) in set(days)]
    want = sorted({(c, n) for c, n, _ in days} | {(ELSE[c], n) for c, n, _ in days})
    with ProcessPoolExecutor(a.workers) as ex:
        held = dict(ex.map(study, [(c, n, a.watched, a.nets) for c, n in want]))
        print(f"{len(held)} cities watched for {a.watched} days, {time.time() - t0:.0f} s", flush=True)
        jobs = [(c, n, s, label, *held[(of, n)][a.kind]) for c, n, s in days for label, of in (("learned", c), ("learned elsewhere", ELSE[c]))]
        rows = list(ex.map(job, jobs))
    pairs = [("learned", "usual belief"), ("learned", "learned elsewhere"), ("learned", "truth"), ("learned", "reflex"), ("learned", "nothing"),
             ("learned elsewhere", "nothing"), ("usual belief", "nothing"), ("truth", "nothing"), ("truth", "usual belief")]
    out = {"all": ur.simple(old + rows, pairs)}
    for c in un.CITIES:
        some = [r for r in old + rows if r["city"] == c]
        if some:
            out[c] = {k: v if isinstance(v, int) else v[0] for k, v in ur.simple(some, pairs).items() if not isinstance(v, dict)}
    for k, v in out.items():
        print(k, json.dumps(v), flush=True)
    print(f"{time.time() - t0:.0f} s")
    if a.record:
        un.save(f"learned_{a.split}", {"watched": a.watched, "kind": a.kind, "nets": Path(a.nets).name, "verdict": out,
                                       "beliefs": [{"city": c, "district": n, **v} for (c, n), v in held.items()], "rows": rows})


if __name__ == "__main__":
    main()
