"""E4 and E6: the network supervisor against single-lever controllers
(docs/e4-supervisor.md).

    python -m experiments.e4 tune                          # baselines, on training cities
    python -m experiments.e4 run --split validation        # rehearsal
    python -m experiments.e4 run --split held-out --record
    python -m experiments.e4 run --split held-out --city uxsim --record"""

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

SEEDS = {"train": 110_000, "validation": 120_000, "held-out": 130_000, "reserve": 140_000}
LEVEL, INCIDENT = (0.7, 1.3), 0.5
TUNED = Path("models/baselines.json")
POLICY = Path("models/local_policy.npz")
MAIN = ("nothing", "perimeter", "speed limits", "guidance", "closure", "local rule", "supervisor", "supervisor, oracle")
ALONE = ("gate only", "speed only", "lane only", "advice only", "no advice", "plans first")
SENSORS = ("history", "+counts", "+reports", "+occupancy", "+pattern")
DRIVERS = ("mixed rule", "open roads", "open roads, drivers in doubt")  # docs/rule-study.md, section 5
FOLLOW = ("half followed", "ignored")

GRID = {
    "perimeter": [dict(share=s, kp=a, ki=b) for s in (0.7, 1.0, 1.4, 2.0) for a, b in ((1.0, 0.25), (2.0, 0.5), (0.5, 0.1))],
    "speed limits": [dict(occupancy=o, gain=g, least=v) for o in (0.3, 0.5, 0.7) for g in (0.5, 1.0) for v in (20.0, 30.0)],
    "guidance": [dict(k=k, smooth=s) for k in (0.5, 1.0, 2.0, 4.0, 8.0) for s in (0.0, 0.5, 0.8)],
}


def critical(d) -> float:
    """Vehicles inside at which most trips finish: eight busy days without
    control in the world model (what a city would read from its records)."""
    import jax
    import jax.numpy as jnp

    from ripple_lab import days as dy
    from ripple_lab import world_model as wm

    rng = np.random.default_rng(5)
    f = jax.jit(lambda a, o: wm.rollout(d.g, d.r, a, (jnp.ones_like(o), o, 0 * o, 0 * o), w=wm.start(d.g, d.r)))
    best = []
    for _ in range(8):
        day = dy.draw(rng, d.net, d.r.od, (1.1, 1.3), 0.0)
        _, on, _, _, _, left = f(jnp.asarray(d.arrivals(day.level)), jnp.asarray(day.open_, jnp.float32))
        out = np.diff(np.asarray(left)[:, d.net.exit].sum(1), prepend=0.0)
        smooth = np.convolve(out, np.ones(5) / 5, "same")
        best.append(float(np.asarray(on)[:, d.net.inner].sum(1)[int(np.argmax(smooth))]))
    return float(np.median(best))


def controller(label: str, d, day, seed: int, tuned: dict, rule, n_star: float, option=None):
    from ripple_lab import local_policy as lp
    from ripple_lab import supervisor as sv

    if label == "nothing":
        return sv.Nothing(d)
    if label == "perimeter":
        o = option or tuned[label]
        return sv.Perimeter(d, o["share"] * n_star, o["kp"], o["ki"])
    if label == "speed limits":
        return sv.SpeedLimits(d, **(option or tuned[label]))
    if label == "guidance":
        return sv.LocalRule(d, lp.marginal(**(option or tuned[label])))
    if label == "local rule":
        return sv.LocalRule(d, rule)
    if label == "mixed rule":
        return sv.LocalRule(d, np.load("models/local_policy_mixed.npz")["weights"])
    if label == "formula":  # docs/rule-study.md
        return sv.LocalRule(d, lp.line(**option))
    know = dict(seed=seed)
    make = lambda k=None, **kw: sv.Supervisor(d, sv.Knowledge(d, day, **{"mode": "realistic", **know, **(k or {})}), seed=seed, threads=1, **kw)  # noqa: E731
    if label.startswith("open roads"):  # docs/rule-study.md: no link closures, the rule trained with mixed drivers
        return make(dict(drivers=0.1 if "doubt" in label else 1.0), rule=np.load("models/local_policy_mixed.npz")["weights"],
                    kinds=("gate", "speed", "lane", "advice"))
    if label in ("supervisor", *FOLLOW):
        return make(rule=rule)
    if label == "impatient":
        return make(rule=rule, patience=False)
    if label == "plans first":
        return make(rule=rule, trust="equal")
    if label == "supervisor, oracle":
        return make({"mode": "oracle"}, rule=rule)
    if label in ("closure", "gate only", "speed only", "lane only", "advice only"):
        return make(kinds=({"closure": "close"}.get(label, label.split()[0]),))
    if label == "no advice":
        return make(kinds=("gate", "speed", "lane", "close"))
    if label in SENSORS:
        k = SENSORS.index(label)
        return make(dict(counts=k >= 1, reports=k >= 2, occupancy=k >= 3, pattern=k >= 4),
                    rule=rule if k >= 3 else None)  # the local rule needs the occupancy sensors
    raise ValueError(label)


def job(a):
    name, seeds, labels, city, options, major, switch = a
    import jax

    from ripple_lab import days as dy
    from ripple_lab import supervisor as sv

    warnings.filterwarnings("ignore")
    jax.config.update("jax_compilation_cache_dir", "data/jax_cache")
    d = sv.District(name, major=major, switch=switch)
    tuned = json.loads(TUNED.read_text()).get(city, {}) if TUNED.exists() else {}
    rule = np.load(POLICY)["weights"] if POLICY.exists() else None
    n_star = critical(d)
    rows = []
    for seed in seeds:
        day = dy.draw(np.random.default_rng(seed), d.net, d.r.od, LEVEL, INCIDENT)
        for label in labels:
            for q, option in enumerate(options.get(label, [None])):
                c = controller(label, d, day, seed, tuned, rule, n_star, option)
                follow = {"half followed": 0.5, "ignored": 0.0}.get(label, 1.0)
                o = (sv.drive_uxsim if city == "uxsim" else sv.drive)(d, day, c, follow, seed)
                shut = np.asarray(o.applied.shut)
                rows.append({"district": name, "day": seed, "controller": label, "option": q, "level": day.note["mean_level"],
                             "incident": bool(day.note["incident"]), "J": o.J, "slower_crossing": o.slower, "left": o.left, "line": np.round(o.line, 1).tolist(), "seconds": o.seconds,
                             "most_shut": int(shut.sum(0).max()), "holds": sum(x["hold"] for x in o.log), "decisions": len(o.log),
                             "levers": [[x[0] for x in y["actions"]] for y in o.log],
                             "slowest_s": max((x["seconds"] for x in o.log), default=0.0),
                             "expected": float(sum(x["expected_gain"] for x in o.log[:1]))})
    return rows


def play(split, labels, days, city="unsim", options=None, workers=14, first=0, major=None, switch=1.0):
    from ripple_lab import osm

    names = [k for k, x in osm.districts().items() if x["split"] == split]
    size = {k: len(osm.district(k)["link"]) for k in names}
    jobs = [(n, list(range(SEEDS[split] + 100 * i + q, SEEDS[split] + 100 * i + first + days, 4))[: (days + 3) // 4], tuple(labels), city, options or {}, major, switch)
            for i, n in enumerate(names) for q in range(first, first + min(4, days))]
    jobs.sort(key=lambda j: -size[j[0]])
    with ProcessPoolExecutor(workers) as ex:
        return [r for rows in ex.map(job, jobs) for r in rows]


def table(rows, base="nothing"):
    """Per controller: total time relative to doing nothing, with a 95%
    interval from resampling districts and days, and the guardrail counts."""
    key = lambda r: (r["district"], r["day"])  # noqa: E731
    J = {}
    for r in rows:
        J.setdefault(r["controller"] if r["option"] == 0 else f"{r['controller']} #{r['option']}", {})[key(r)] = r
    days = sorted(J[base])
    dist = sorted({k[0] for k in days})
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(2000):
        pick = []
        for n in rng.choice(dist, len(dist)):
            own = [i for i, k in enumerate(days) if k[0] == n]
            pick += list(rng.choice(own, len(own)))
        draws.append(pick)
    zero = np.array([J[base][k]["J"] for k in days])
    out = {}
    for c, x in J.items():
        v = np.array([x[k]["J"] for k in days])
        ci = np.quantile([v[p].sum() / zero[p].sum() - 1 for p in draws], (0.025, 0.975))
        harm = v - zero > np.maximum(2.0, 0.02 * zero)
        ok = np.array([J[base][k]["left"] <= 50 for k in days])  # days that clear by themselves
        out[c] = {"total_of_days_that_clear": float(v[ok].sum() / zero[ok].sum() - 1), "days_that_clear": int(ok.sum()), "total": float(v.sum() / zero.sum() - 1), "ci": [float(q) for q in ci], "mean": float((v / zero).mean() - 1),
                  "better": int((zero - v > np.maximum(2.0, 0.02 * zero)).sum()), "worse": int(harm.sum()), "worst": float((v / zero).max() - 1),
                  "line_over": int(sum(max(a - b for a, b in zip(x[k]["line"], J[base][k]["line"])) > 60 for k in days)), "more_left": int(sum(
                      x[k]["left"] > J[base][k]["left"] + 10 for k in days)),
                  "two_shut": int(sum(x[k]["most_shut"] > 1 for k in days)), "holds": sum(x[k]["holds"] for k in days),
                  "decisions": sum(x[k]["decisions"] for k in days), "days": len(days)}
    return out, J, days, draws


def against(J, days, draws, a, b):
    """Total time under a relative to b, with a 95% interval."""
    x, y = (np.array([J[c][k]["J"] for k in days]) for c in (a, b))
    return float(x.sum() / y.sum() - 1), [float(q) for q in np.quantile([x[p].sum() / y[p].sum() - 1 for p in draws], (0.025, 0.975))]


def show(t):
    for c, r in t.items():
        print(f"{c:22s} clear {100 * r['total_of_days_that_clear']:+6.1f}% ({r['days_that_clear']}) total {100 * r['total']:+6.1f}% [{100 * r['ci'][0]:+.1f}, {100 * r['ci'][1]:+.1f}] mean {100 * r['mean']:+6.1f}% "
              f"better {r['better']:3d} worse {r['worse']:3d} worst {100 * r['worst']:+.0f}% queue {r['line_over']} left {r['more_left']} "
              f"shut {r['two_shut']} hold {r['holds']}/{r['decisions']} of {r['days']} days", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["tune", "run"])
    p.add_argument("--split", default="validation")
    p.add_argument("--days", type=int, default=16)
    p.add_argument("--city", default="unsim")
    p.add_argument("--sets", default="main")
    p.add_argument("--major", type=float, default=None, help="the city's priority for the larger road at a junction")
    p.add_argument("--first", type=int, default=0, help="number of the first day of each district")
    p.add_argument("--switch", type=float, default=1.0, help="the city's share of drivers who look again at every update")
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    t0 = time.time()
    if a.what == "tune":
        best, record = {}, {}
        for city in ("unsim", "uxsim"):  # each city's rivals are tuned on that city
            t, *_ = table(play("train", ("nothing", *GRID), 2, city, options=GRID, workers=a.workers))
            show(t)
            best[city] = {c: g[min(range(len(g)), key=lambda q: t[c if q == 0 else f"{c} #{q}"]["total"])] for c, g in GRID.items()}
            record[city] = {c: [{**o, **t[c if q == 0 else f"{c} #{q}"]} for q, o in enumerate(g)] for c, g in GRID.items()}
        TUNED.write_text(json.dumps(best, indent=1) + "\n", encoding="utf-8")
        from ripple_lab.provenance import code_version

        Path("results/e4").mkdir(parents=True, exist_ok=True)
        Path("results/e4/tuning.json").write_text(json.dumps({"code": code_version(), "chosen": best, "grid": record}, indent=1) + "\n", encoding="utf-8")
        print(best, f"{time.time() - t0:.0f} s")
        return
    sets = {"main": MAIN, "alone": ALONE, "sensors": SENSORS, "follow": FOLLOW, "drivers": DRIVERS, "plans": DRIVERS[:2]}
    labels = list(dict.fromkeys(["nothing"] + [c for s in a.sets.split(",") for c in sets.get(s, (s,))]))
    rows = play(a.split, labels, a.days, a.city, workers=a.workers, first=a.first, major=a.major, switch=a.switch)
    t, J, days, draws = table(rows)
    show(t)
    out = {"split": a.split, "city": a.city, "first": a.first, "major": a.major, "switch": a.switch, "table": t, "rows": rows}
    singles = [c for c in ("perimeter", "speed limits", "guidance", "closure") if c in t]
    if singles:
        best = min(singles, key=lambda c: t[c]["total"])
        out["best_single"] = best
        for c in ("supervisor", "supervisor, oracle", "local rule"):
            if c in t:
                out[f"{c} against {best}"] = against(J, days, draws, c, best)
                print(c, "against", best, out[f"{c} against {best}"])
    for x, y in (("open roads, drivers in doubt", "open roads"), ("open roads, drivers in doubt", "mixed rule"), ("open roads", "mixed rule")):
        if x in t and y in t:
            out[f"{x} against {y}"] = against(J, days, draws, x, y)
            print(x, "against", y, out[f"{x} against {y}"])
    if "local rule" in t and "supervisor" in t:
        out["supervisor against local rule"] = against(J, days, draws, "supervisor", "local rule")
        print("supervisor against local rule", out["supervisor against local rule"])
    print(f"{time.time() - t0:.0f} s")
    if a.record:
        from ripple_lab.provenance import code_version

        out["code"] = code_version()
        path = Path("results/e4") / f"{a.split}_{a.city}{'' if a.major is None else f'-major{a.major}'}{'' if a.switch == 1 else f'-switch{a.switch:g}'}{'' if a.first == 0 else f'-from{a.first}'}_{a.sets.replace(',', '-')}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
