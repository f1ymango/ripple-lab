"""Train the local policy (ripple_lab/local_policy.py) by evolution strategies
inside the compiled world model, on the training cities.

    python -m experiments.train_policy --minutes 12 --seed 0 --hidden 8 --out data/policies/h8-s0.npz

Every generation, ``--pairs`` mirrored pairs of weight vectors control the
same handful of days; a weight vector's score is the mean of J relative to
doing nothing. Days with demand levels 0.7-1.3, half with an incident. With
``--share 0.1`` each day has its own share of drivers who look at the times
again every five minutes, from 0.1 to all of them (docs/rule-study.md)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from ripple_lab import days as dy
from ripple_lab import local_policy as lp
from ripple_lab import osm
from ripple_lab import settings as st
from ripple_lab import world_data as data
from ripple_lab import world_fast as wf


class Pool:
    """Days of many districts, ready to run."""

    def __init__(self, names, per: int, seed: int, level=(0.7, 1.3), share: float = 1.0):
        self.items = []
        for i, name in enumerate(names):
            sc = osm.district(name)
            net = st.Network(sc)
            g, r = data.graph(sc)
            rng = np.random.default_rng([seed, i])
            one = np.ones((1, len(g.tf), dy.PERIODS), np.float32)
            for _ in range(per):
                d = dy.draw(rng, net, r.od, level, 0.5)
                pre = wf.prepare(g, r._replace(od=r.od * d.split))
                if share < 1:
                    pre["share"] = float(np.exp(rng.uniform(np.log(share), 0)))
                a = data.arrivals(sc, d.level[None], horizon_s=dy.HORIZON_S)
                s = (one, d.open_[None].astype(np.float32), 0 * one, 0 * one)
                self.items.append((name, pre, a, s))
        self.J0 = np.array([wf.rollout(p, a, s)[0].sum() for _, p, a, s in self.items])

    def score(self, k: int, weights) -> np.ndarray:
        """J of each weight vector on day k, relative to doing nothing."""
        _, pre, a, s = self.items[k]
        many = [np.broadcast_to(x, (len(weights), *x.shape[1:])) for x in s]
        return wf.rollout(pre, a, many, policy=weights, start=1)[0].sum(1) / self.J0[k]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--minutes", type=float, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hidden", type=int, default=8)
    p.add_argument("--pairs", type=int, default=64)
    p.add_argument("--days", type=int, default=8, help="days per generation")
    p.add_argument("--per", type=int, default=16, help="days per district in the pool")
    p.add_argument("--sigma", type=float, default=0.08)
    p.add_argument("--lr", type=float, default=0.03)
    p.add_argument("--share", type=float, default=1.0, help="least share of drivers who look again")
    p.add_argument("--begin", default=None, help="weights to begin from")
    p.add_argument("--out", default="data/policies/policy.npz")
    a = p.parse_args()
    split = lambda s: [k for k, d in osm.districts().items() if d["split"] == s]  # noqa: E731
    train, valid = Pool(split("train"), a.per, 1000 + a.seed, share=a.share), Pool(split("validation"), 16, 77, share=a.share)
    rng = np.random.default_rng(a.seed)

    def check(w):
        r = np.array([valid.score(k, np.stack(w)) for k in range(len(valid.items))])
        return r.mean(0), (r * valid.J0[:, None]).sum(0) / valid.J0.sum(), r.max(0)

    ks = (0.5, 1.0, 2.0, 4.0, 8.0)
    m, t, w = check([lp.marginal(k) for k in ks])
    print("marginal-cost guidance k", ks, "mean ratio", m.round(4), "total", t.round(4), "worst", w.round(2), flush=True)
    w0 = lp.marginal(2.0, 0.0, a.hidden)
    w0[2 * (lp.POLICY_F + 1):] = rng.normal(0, 0.1, len(w0) - 2 * (lp.POLICY_F + 1))
    if a.begin:
        w0 = np.load(a.begin)["weights"]
        print("begins at", [z.round(4) for z in check([w0])], flush=True)
    x, mom, var, best = w0.astype(float), 0.0, 0.0, (9.0, w0)
    slow = x.copy()  # running mean of the weights: what is kept
    t0, gen = time.time(), 0
    while time.time() - t0 < 60 * a.minutes:
        gen += 1
        e = rng.normal(0, 1, (a.pairs, len(x)))
        both = np.concatenate([x + a.sigma * e, x - a.sigma * e]).astype(np.float32)
        ks = rng.choice(len(train.items), a.days, replace=False, p=train.J0 / train.J0.sum())
        f = np.mean([np.minimum(train.score(k, both), 3.0) for k in ks], axis=0)
        rank = np.empty(len(f))
        rank[np.argsort(f)] = np.linspace(-0.5, 0.5, len(f))
        grad = ((rank[:a.pairs] - rank[a.pairs:])[:, None] * e).mean(0) / a.sigma + 1e-3 * x
        mom, var = 0.9 * mom + 0.1 * grad, 0.99 * var + 0.01 * grad**2
        lr = a.lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * min(1.0, (time.time() - t0) / (60 * a.minutes)))))
        x = x - lr * (mom / (1 - 0.9**gen)) / (np.sqrt(var / (1 - 0.99**gen)) + 1e-8)
        slow += (x - slow) / min(gen, 50)
        if gen % 50 == 0:
            m, t, w = check([slow.astype(np.float32)])
            print(f"gen {gen} {time.time() - t0:.0f}s train {f.mean():.4f} | validation mean {m[0]:.4f} total {t[0]:.4f} worst {w[0]:.2f}", flush=True)
            if t[0] < best[0]:
                best = (float(t[0]), slow.astype(np.float32))
                Path(a.out).parent.mkdir(parents=True, exist_ok=True)
                np.savez(a.out, weights=best[1], hidden=a.hidden, validation_total=best[0], generation=gen)
    print("best", best[0])


if __name__ == "__main__":
    main()
