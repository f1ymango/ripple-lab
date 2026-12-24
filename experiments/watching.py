"""E7 step 2: learning how a city behaves by watching it (docs/understanding-plan.md, section 14).

    python -m experiments.watching practice --split validation --cities 210   # imagined cities
    python -m experiments.watching practice --split train --cities 1050
    python -m experiments.watching train --out models/learned_belief.npz
    python -m experiments.watching exam --split held-out --each 12 --record   # cities of the engine"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")

import numpy as np

DATA = Path(os.environ.get("RIPPLE_PRACTICE", "data/watching"))
WATCHED = (4, 8, 16, 24)  # days
SEED = {"train": 1, "validation": 2}


def gentle():
    """Give way to whatever else the computer does."""
    warnings.filterwarnings("ignore")
    if os.name == "nt":
        import ctypes

        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)


def city(a):
    from ripple_lab import watching as wa

    name, seed = a
    rng = np.random.default_rng(seed)
    x = wa.practice(name, rng, int(rng.choice(WATCHED)))
    d = wa.imagined(name, int(np.ceil(20 * x["hidden"][2] - 1e-9)))
    number, group = wa.rivals(d.g)
    return {**x, "name": name, "seed": seed, "cap": np.asarray(d.g.cap, np.float32), "number": number, "group": group}


def practice(split, cities, workers, first=0):
    from ripple_lab import osm

    names = [k for k, x in osm.districts().items() if x["split"] == split]
    DATA.mkdir(parents=True, exist_ok=True)
    jobs = [(names[i % len(names)], [SEED[split], i]) for i in range(first, first + cities)]
    t0, done = time.time(), []
    out = DATA / f"{split}-{first}.pkl"
    with ProcessPoolExecutor(workers, initializer=gentle) as ex:
        for k, f in enumerate(as_completed([ex.submit(city, j) for j in jobs]), 1):
            done.append(f.result())
            if k % 200 == 0 or k == len(jobs):
                with out.with_suffix(".tmp").open("wb") as h:
                    pickle.dump(done, h)
                os.replace(out.with_suffix(".tmp"), out)
                print(f"{split}: {k} of {len(jobs)} imagined cities, {time.time() - t0:.0f} s", flush=True)


def load(split):
    out = []
    for f in sorted(DATA.glob(f"{split}-*.pkl")):
        with f.open("rb") as h:
            out += pickle.load(h)
    return out


def corner_table(cities):
    """One row per junction option that mattered in some way: what replaying showed as the network reads it
    and as it is, the misfit it adds on later days, and which junction it is of."""
    from ripple_lab import learned_belief as lb
    from ripple_lab import watching as wa

    X, now_, Y, C = [], [], [], []
    for i, c in enumerate(cities):
        x, _ = lb.seen_corner(c["junction_past"], c["cap"], c["number"], c["group"], c["watched"])
        now, then = (wa.gains(c[k], c["number"], c["group"]) for k in ("junction_past", "junction_later"))
        some = lambda g: np.where(np.isfinite(g), np.abs(g), 0).max((1, 2)) > 1.0  # noqa: E731
        use = np.isfinite(now) & (some(now) | some(then))[:, None, None]
        X.append(x[use])
        now_.append(now[use])
        Y.append(then[use])
        C.append(np.stack([np.full(use.sum(), i), np.nonzero(use)[0]], 1))
    return np.concatenate(X).astype(np.float32), *(np.concatenate(q) for q in (now_, Y, C))


def chosen_gain(say, y, c) -> float:
    """What is gained on later days by the option with the lowest ``say`` at every junction, if below zero,
    as a share of the most that could be."""
    key = c[:, 0] * 10_000 + c[:, 1]
    order = np.argsort(key, kind="stable")
    cut = np.flatnonzero(np.diff(key[order], prepend=-1))
    at = np.repeat(np.arange(len(cut)), np.diff([*cut, len(order)]))
    low = np.minimum.reduceat(say[order], cut)
    pick = (say[order] == low[at]) & (low[at] < 0)
    return float(y[order][pick].sum() / np.minimum(np.minimum.reduceat(y[order], cut), 0).sum())


def train(steps, seed, say=print):
    from ripple_lab import learned_belief as lb
    from ripple_lab import watching as wa

    tr, va, rng, note = load("train"), load("validation"), np.random.default_rng(seed), {}
    say(f"{len(tr)} imagined cities to practise in, {len(va)} to check")
    scaled = lambda net, mean, sd: [((net[0][0] / sd[:, None]).astype(np.float32), (net[0][1] - (mean / sd) @ net[0][0]).astype(np.float32)), *net[1:]]  # noqa: E731

    # the dials: how much more of the vehicles a belief will misplace than the best one asked
    ask = lambda cs: np.stack([lb.asked_whole(c["beliefs"], c["judged"], c["watched"]) for c in cs]).astype(np.float32)  # noqa: E731
    wrong = lambda cs: np.stack([c["wrong"][1:] for c in cs])  # noqa: E731
    x, y, vx, vy = ask(tr), wrong(tr), ask(va), wrong(va)
    y, usual, floor = y - y.min(1, keepdims=True), np.mean([c["wrong"][0] for c in va]), vy.min(1).mean()
    mean, sd = x.mean((0, 1)), x.std((0, 1)) + 0.05
    held = lambda k: float(vy[np.arange(len(vy)), k].mean())  # noqa: E731

    def batch(r):
        i = r.integers(0, len(x), 128)
        return (x[i] - mean) / sd, 10 * y[i], 1 / (0.05 + y[i])

    whole, best = lb.learn(batch, lambda n: held(np.argmin(lb.play(n, (vx - mean) / sd)[..., 0], 1)), lb.network([x.shape[-1], 64, 64, 1], rng), steps, seed=seed,
                           say=lambda *v: say("  dials", *v), every=max(1, steps // 8))
    note["dials, share misplaced"] = {"usual": float(usual), "by rule": held([np.argmin(wa.score(c["judged"])) for c in va]), "learned": best, "best asked": float(floor)}

    # who goes first at a junction
    X, _, Y, _ = corner_table(tr)
    VX, now, VY, VC = corner_table(va)
    m2, s2 = X.mean(0), X.std(0) + 0.05
    t = lb.squash(Y)
    corner, best = lb.learn(lambda r: ((X[(i := r.integers(0, len(X), 2048))] - m2) / s2, t[i], np.ones(2048)), lambda n: -chosen_gain(lb.play(n, (VX - m2) / s2)[:, 0], VY, VC),
                            lb.network([X.shape[1], 64, 64, 1], rng), steps, seed=seed, say=lambda *v: say("  junctions", *v), every=max(1, steps // 8))
    note["junctions, share of the possible gain"] = {"by rule": chosen_gain(now + wa.MARGIN, VY, VC), "learned": -best}

    # candidate c: told the answers in practice
    see = lambda cs: np.stack([lb.seen_whole(c["anchors"], c["watched"]) for c in cs]).astype(np.float32)  # noqa: E731
    label = lambda cs: np.stack([[np.log(c["hidden"][0]) / lb.SCALE, c["hidden"][1], c["hidden"][2] / 0.3] for c in cs])  # noqa: E731
    s, vs, lab, vl = see(tr), see(va), label(tr), label(va)
    m3, s3, names = s.mean(0), s.std(0) + 0.05, []
    for k in range(3):
        n, _ = lb.learn(lambda r, k=k: ((s[(i := r.integers(0, len(s), 256))] - m3) / s3, lab[i, k], np.ones(256)),
                        lambda n, k=k: float(np.mean((lb.play(n, ((vs - m3) / s3).astype(np.float32))[:, 0] - vl[:, k]) ** 2)), lb.network([s.shape[1], 64, 64, 1], rng), steps // 2, seed=seed, every=max(1, steps // 8))
        names.append(scaled(n, m3, s3))
    return lb.Learned(scaled(whole, mean, sd), scaled(corner, m2, s2), names), {**note, "practice": len(tr), "check": len(va)}


def examine(a):
    """One city of the engine: watch it, form every candidate's belief, foresee other days."""
    name, seed, watched, later, path = a
    import jax

    from ripple_lab import learned_belief as lb
    from ripple_lab import watching as wa
    from ripple_lab.rollout import right_of_way

    jax.config.update("jax_compilation_cache_dir", "data/jax_cache")
    rng = np.random.default_rng(seed)
    h = wa.draw_hidden(rng)
    d = wa.city_of(name, h)
    rec, *_ = wa.watch(d, rng, watched)
    new, on, arr, trips = wa.watch(d, rng, later)
    t0 = time.time()
    held = lb.learned(lb.read(path), d, rec, watched, rng)
    seconds = time.time() - t0
    for k in (4, 8, 16):  # had it watched for fewer days
        held[f"watched {k} days"] = lb.learned(None, d, wa.take(rec, slice(0, k)), k, rng)["watched"]
    beliefs = {"usual": ((1.0, 1.0, 0.1), None), **held, "truth": ((h.share, h.follow, h.drop), right_of_way(d.sc, h.major))}
    number, _ = wa.rivals(d.g)
    big = right_of_way(d.sc, 0.9) > 1
    lead = lambda r: 0.0 if r is None else float(np.log(r[big & (number >= 0)]).mean() - np.log(r[~big & (number >= 0)]).mean())  # noqa: E731
    return dict(district=name, seed=seed, hidden=[float(x) for x in h], watched=watched, seconds=seconds,
                off={k: wa.ahead(wa.believed(d, *b, r), new, on, (2, 4, 6), arr, trips) for k, (b, r) in beliefs.items()},
                beliefs={k: [*(float(x) for x in b), lead(r)] for k, (b, r) in held.items()})


def judge(rows, draws=10_000) -> dict:
    """The conditions of section 14 for both learners. Districts are resampled, then their cities."""
    from scipy.stats import spearmanr

    e = {k: np.array([r["off"][k] for r in rows]) for k in rows[0]["off"]}
    h, of = np.array([r["hidden"] for r in rows]), np.array([r["district"] for r in rows])
    rng, where = np.random.default_rng(0), [np.flatnonzero(of == n) for n in sorted(set(of))]
    picks = [np.concatenate([rng.choice(where[i], len(where[i])) for i in rng.integers(0, len(where), len(where))]) for _ in range(draws)]

    def against(a, b, keep=np.ones(len(rows), bool)):
        x = [e[a][p[keep[p]]].mean() / e[b][p[keep[p]]].mean() - 1 for p in picks if keep[p].any()]
        return [float(e[a][keep].mean() / e[b][keep].mean() - 1), [float(q) for q in np.quantile(x, (0.025, 0.975))]]

    equal, first = h[:, 3] <= 0.5, h[:, 3] >= 0.7
    out = {"cities": len(rows), "with equal rights": int(equal.sum()), "with the largest road well first": int(first.sum()),
           "misplaced": {k: float(v.mean()) for k, v in e.items()}, "misplaced, largest road well first": {k: float(v[first].mean()) for k, v in e.items()},
           **{f"{k} against usual": against(k, "usual") for k in ("replayed", "named", "truth")}, "network against watched": against("network", "watched")}
    for k in ("watched", "network"):
        b = np.array([r["beliefs"][k] for r in rows])
        back = {q: float(spearmanr(b[:, i], h[:, i])[0]) for i, q in enumerate(("share", "follow", "drop", "right of way"))}
        x = {"against usual": against(k, "usual"), "against replayed, equal rights": against(k, "replayed", equal),
             "against replayed, largest road well first": against(k, "replayed", first), "read back": back}
        x.update(L1=x["against usual"][0] <= -0.2 and x["against usual"][1][1] < 0, L2=x["against replayed, equal rights"][0] <= 0.05,
                 L3=x["against replayed, largest road well first"][1][1] < 0, L4=min(back.values()) >= 0.8)
        out[k] = {**x, "pass": bool(x["L1"] and x["L2"] and x["L3"] and x["L4"])}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["practice", "train", "exam"])
    p.add_argument("--split", default="train")
    p.add_argument("--cities", type=int, default=1050)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="models/learned_belief.npz", help="the networks: written by train, read by exam")
    p.add_argument("--each", type=int, default=12, help="exam: cities per district")
    p.add_argument("--watched", type=int, default=24)
    p.add_argument("--later", type=int, default=6)
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    t0 = time.time()
    if a.what == "practice":
        return practice(a.split, a.cities, a.workers, a.first)
    if a.what == "train":
        net, note = train(a.steps, a.seed, lambda *v: print(*v, flush=True))
        net.save(a.out)
        return print(note, f"{time.time() - t0:.0f} s")
    from ripple_lab import osm

    names = [k for k, x in osm.districts().items() if x["split"] == a.split]
    jobs = [(n, [91, q, i], a.watched, a.later, a.out) for q in range(a.first, a.first + a.each) for i, n in enumerate(names)]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(examine, jobs))
    verdict = judge(rows)
    for k, v in verdict.items():
        print(k, json.dumps(v), flush=True)
    print(f"{time.time() - t0:.0f} s, beliefs {np.mean([r['seconds'] for r in rows]):.0f} s each")
    if a.record:
        from experiments.understanding import save

        save(f"watching_{a.split}", {"watched": a.watched, "later": a.later, "verdict": verdict, "rows": rows})


if __name__ == "__main__":
    main()
