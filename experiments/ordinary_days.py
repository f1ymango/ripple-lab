"""Learning a city from ordinary days, without experiments (docs/ordinary-days.md).

    python -m experiments.ordinary_days --split validation --each 2 --try-advice   # the trial that settled the design
    python -m experiments.ordinary_days --split train --each 2 --seed 58 --record  # the test

New cities hide all four behaviours. Each is learned three times from equally many days:

- *trials*: with random trials of advice, gates and speed limits, as before;
- *ordinary*: the same days, on which nothing is tried;
- *on duty*: the first of those ordinary days, then days on which the planner works with what it knows so far.

The same planner then drives the same new days near a jam with each belief."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from experiments import understanding as un
from experiments import understanding_edge as ue
from experiments import understanding_real as ur
from experiments.watching import gentle

FIRST_DAY = 20_000_000  # no other run uses such days
BELIEFS = ("trials", "ordinary", "on duty")
LOG = Path("data/ordinary_days")  # what is done so far, should a run break off


def planner(d, day, seed, belief, right, w):
    """The planner of section 13 that is sure of its physics, told a belief."""
    from ripple_lab import supervisor as sv
    from ripple_lab import watching as wa

    change = dict(ue.REPAIRS[ur.VERSION["truth"]])
    know = sv.Knowledge(d, day, seed=seed, doubt=change.pop("doubt"))
    know.nets = wa.possible(d, belief, right, know.days)
    know.pre = know.nets[0]
    return sv.Supervisor(d, know, un.OPEN, w, seed, threads=1, **change)


def cache():
    import warnings

    import jax

    warnings.filterwarnings("ignore")
    jax.config.update("jax_compilation_cache_dir", "data/jax_cache")


def city(name, q, i, seed):
    """A new city, its hidden behaviours, and the seeds of everything that is drawn in it."""
    from ripple_lab import watching as wa

    rng = np.random.default_rng([seed, q, i])
    h = wa.draw_hidden(rng)
    return wa.city_of(name, h), h, int(rng.integers(2**31)), [int(x) for x in rng.integers(2**31, size=4)]


def study(a):
    """One part of one city, so that the parts can run side by side: a belief formed in one of the three ways and how
    well it foresees later days, or (``part`` "days") the same for the usual belief and the truth, with the first days near a jam."""
    name, q, i, seed, part, watched, duty, wanted = a
    from ripple_lab import learned_belief as lb
    from ripple_lab import watching as wa
    from ripple_lab.rollout import right_of_way

    cache()
    t0 = time.time()
    d, h, days, own = city(name, q, i, seed)
    w, out = np.load(un.MIXED)["weights"], {}
    form = lambda rec, k: lb.learned(None, d, rec, len(rec.on), np.random.default_rng(own[k]))["watched"]  # noqa: E731
    if part == "days":
        ask = {"usual": ((1.0, 1.0, 0.1), None), "truth": (h[:3], right_of_way(d.sc, h.major))}
        first = FIRST_DAY + 1_000_000 * (seed % 10) + 1000 * (100 * q + i)
        out["days"] = [s for s in range(first, first + 24) if ue.edge(d, ue.draw(d, s), w) > ue.EDGE][:wanted]
    else:
        rec, *_ = wa.watch(d, np.random.default_rng(days), watched, trials=part == "trials")
        if part == "on duty":
            before = wa.take(rec, slice(0, watched - duty))
            start = form(before, 1)
            worked = wa.on_duty(d, np.random.default_rng(own[2]), duty, lambda day, s: planner(d, day, s, *start, w))
            out["advice shown"] = float((worked.setting[3] > 0).any(2).sum(1).mean())  # links per day
            rec = wa.join(before, worked)
        belief, right = form(rec, 0)
        ask = {part: (belief, right)}
        number, _ = wa.rivals(d.g)
        big = right_of_way(d.sc, 0.9) > 1
        lead = float(np.log(right[big & (number >= 0)]).mean() - np.log(right[~big & (number >= 0)]).mean())
        out["learned"], out["read"] = ([float(x) for x in belief], [float(x) for x in right]), [*(float(x) for x in belief), lead]
    new, on, arr, trips = wa.watch(d, np.random.default_rng(own[3]), 6)
    known = lambda b: np.where(np.isfinite(b), b, 0.5)  # noqa: E731
    out["misplaced"] = {k: wa.ahead(wa.believed(d, *known(b), r), new, on, (2, 4, 6), arr, trips) for k, (b, r) in ask.items()}
    return {"district": name, "hidden": [float(x) for x in h], "seconds": time.time() - t0, **out}


def gather(parts) -> dict:
    """The parts of one city, put together."""
    x = {k: parts["days"][k] for k in ("district", "hidden", "days")}
    x["misplaced"] = {k: v for y in parts.values() for k, v in y["misplaced"].items()}
    return {**x, **{k: {b: parts[b][k] for b in BELIEFS} for k in ("learned", "read")}, "advice shown on duty": parts["on duty"]["advice shown"],
            "seconds": {k: y["seconds"] for k, y in parts.items()}}


def run(a):
    name, h, label, held, seed = a
    from ripple_lab import supervisor as sv
    from ripple_lab import watching as wa
    from ripple_lab.rollout import right_of_way

    cache()
    h = wa.Hidden(*h)
    d, w = wa.city_of(name, h), np.load(un.MIXED)["weights"]
    day = ue.draw(d, seed)
    if label in ("nothing", "reflex"):
        c = sv.Nothing(d) if label == "nothing" else sv.LocalRule(d, w)
    elif label == "usual belief":  # with the doubt that suits it best
        change = dict(ue.REPAIRS[ur.VERSION["usual belief"]])
        c = sv.Supervisor(d, sv.Knowledge(d, day, seed=seed), un.OPEN, w, seed, threads=1, **change)
    else:
        c = planner(d, day, seed, *(held if held else (h[:3], right_of_way(d.sc, h.major))), w)
    return {"city": "mixed", "district": name, "day": seed, "controller": label, "J": sv.drive(d, day, c, seed=seed).J}


def finished(ex, f, jobs, name, t0):
    """(job, result) as they are done, kept in a file and counted aloud."""
    LOG.mkdir(parents=True, exist_ok=True)
    work = {ex.submit(f, j): j for j in jobs}
    with (LOG / f"{name}.jsonl").open("w", encoding="utf-8") as log:
        for k, x in enumerate(as_completed(work), 1):
            log.write(json.dumps([work[x][:5], x.result()]) + "\n")
            log.flush()
            if k % 50 == 0 or k == len(jobs):
                print(f"  {name}: {k} of {len(jobs)}, {time.time() - t0:.0f} s", flush=True)
            yield work[x], x.result()


def main():
    from ripple_lab import osm, world_data

    p = argparse.ArgumentParser()
    p.add_argument("--split", default="validation", choices=["validation", "train"])
    p.add_argument("--each", type=int, default=2, help="cities per district")
    p.add_argument("--watched", type=int, default=24)
    p.add_argument("--duty", type=int, default=8, help="of these, days on duty")
    p.add_argument("--days", type=int, default=4, help="days near a jam per city")
    p.add_argument("--seed", type=int, default=55)
    p.add_argument("--workers", type=int, default=13)
    p.add_argument("--try-advice", action="store_true", help="drive with other guesses at the unknown advice too")
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    t0 = time.time()
    names = [k for k, x in osm.districts().items() if x["split"] == a.split]
    size = {k: len(world_data.scenario(k)["link"]) for k in names}
    parts = [(n, q, i, a.seed, part, a.watched, a.duty, a.days) for q in range(a.each) for i, n in enumerate(names) for part in ("on duty", "trials", "ordinary", "days")]
    parts.sort(key=lambda x: (-size[x[0]], x[4] != "on duty"))  # the longest first
    with ProcessPoolExecutor(a.workers, initializer=gentle) as ex:
        found = {}
        for k, x in finished(ex, study, parts, f"{a.split}-{a.seed}-study", t0):
            found.setdefault(k[:3], {})[k[4]] = x
        cities = [gather(found[k]) for k in sorted(found)]
        print(f"{len(cities)} cities learned, {sum(len(c['days']) for c in cities)} days near a jam, {time.time() - t0:.0f} s", flush=True)
        jobs = []
        for c in cities:
            told = dict(c["learned"])
            if a.try_advice:
                (share, _, drop), right = told["ordinary"]
                told |= {f"ordinary, advice {f}": ([share, f, drop], right) for f in (1.0, 0.5)}
            for label in ("nothing", "reflex", "usual belief", "truth", *told):
                jobs += [(c["district"], c["hidden"], label, told.get(label), s) for s in c["days"]]
        jobs.sort(key=lambda x: (-size[x[0]], x[2] in ("nothing", "reflex")))
        rows = [x for _, x in finished(ex, run, jobs, f"{a.split}-{a.seed}-drive", t0)]
    rows.sort(key=lambda r: (r["district"], r["day"], r["controller"]))
    out = verdict(cities, rows)
    for k, v in out.items():
        print(k, json.dumps(v), flush=True)
    print(f"{time.time() - t0:.0f} s")
    if a.record:
        un.save(f"ordinary_days_{a.split}", {"watched": a.watched, "duty": a.duty, "seed": a.seed, "verdict": out, "cities": cities, "rows": rows})


def verdict(cities, rows) -> dict:
    """The conditions of docs/ordinary-days.md, section 5, and what is reported beside them."""
    from scipy.stats import spearmanr

    labels = list(dict.fromkeys(r["controller"] for r in rows))
    learned = [k for k in labels if k not in ("nothing", "reflex", "usual belief", "truth")]
    pairs = [(k, b) for k in learned for b in ("usual belief", "truth", "nothing")] + [(k, "trials") for k in learned if k != "trials"]
    pairs += [(k, "nothing") for k in ("reflex", "usual belief", "truth")] + [("truth", "usual belief")]
    out = ur.simple(rows, pairs)
    J = {k: {} for k in labels}
    for r in rows:
        J[r["controller"]][r["district"], r["day"]] = r["J"]
    J = {k: np.array([v[q] for q in sorted(v)]) for k, v in J.items()}

    def without(a, b, most=5):  # the largest differences, whichever way they point
        keep = np.argsort(np.abs(J[a] - J[b]))[:-most]
        return float(J[a][keep].sum() / J[b][keep].sum() - 1)

    seen = [("on duty", "trials"), ("ordinary", "trials"), ("on duty", "usual belief"), ("ordinary", "usual belief"), ("trials", "usual belief")]
    out["median day"] = {f"{a} against {b}": float(np.median(J[a] / J[b] - 1)) for a, b in seen}
    out["without the five largest differences"] = {f"{a} against {b}": without(a, b) for a, b in seen}
    h, back = np.array([c["hidden"] for c in cities]), {}
    for k in BELIEFS:
        x = np.array([c["read"][k] for c in cities])
        back[k] = {q: float(spearmanr(x[:, i], h[:, i])[0]) if np.isfinite(x[:, i]).all() else None for i, q in enumerate(("share", "follow", "drop", "right of way"))}
    bad = out["days over 10% worse than nothing"]
    for k in ("on duty", "ordinary"):
        x = {"W1": out[f"{k} against usual belief"][1][1] < 0, "W2": max(out[f"{k} against trials"][1][1], out["without the five largest differences"][f"{k} against trials"]) <= 0.05, "W3": bad[k] <= bad["trials"] + 0.02 * out["days"]}
        out[k] = {**x, "pass": all(x.values())}
    return {**out, "read back": back, "cities": len(cities), "misplaced": {k: float(np.mean([c["misplaced"][k] for c in cities])) for k in cities[0]["misplaced"]},
            "links shown advice per day on duty": float(np.mean([c["advice shown on duty"] for c in cities]))}


if __name__ == "__main__":
    main()
