"""What did the local rule learn? One-line formulas against it, in two cities
and with drivers who look again less often (docs/rule-study.md).

    python -m experiments.rule_study explore        # world model, training cities
    python -m experiments.rule_study run --record   # both engines, held-out cities, new days"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")

import numpy as np

from experiments import e4

MIXED = Path("models/local_policy_mixed.npz")  # trained with 10 to 100% of the drivers looking again
FORMULAS = {
    "look ahead": dict(ahead=0.5),
    "look ahead, stay short": dict(ahead=0.5, free=1.5),
    "same everywhere": dict(always=0.5),
}
SETS = {"first": (("local rule", "mixed rule"), FORMULAS),
        "which street": (("mixed rule",), {"look ahead": dict(ahead=0.5), "avoid the full street": dict(occupancy=1.0)})}  # section 8
SWITCH = (1.0, 0.3)
LOOKED_AT = {
    **{f"always {c:g}": dict(always=c) for c in (0.1, 0.2, 0.5, 1.0)},
    **{f"free {c:g}": dict(free=c) for c in (1.0, 4.0, 16.0)},
    **{f"occupancy {c:g}": dict(occupancy=c) for c in (0.5, 1.0, 2.0)},
    **{f"ahead {c:g}": dict(ahead=c) for c in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0)},
    "ahead 0.5 + always 0.3": dict(ahead=0.5, always=0.3), "ahead 0.5 + free 1.5": dict(ahead=0.5, free=1.5),
}


def without(w, f: int | None, usual: float = 0.0):
    """The learned rule blind to measurement f (held at a usual value), or
    without its gates (f None)."""
    from ripple_lab import local_policy as lp

    w, F = np.array(w), lp.POLICY_F
    H = (len(w) - lp.size(0)) // (F + 3)
    line, a, out = w[:2 * (F + 1)].reshape(2, F + 1), w[2 * (F + 1):][:H * (F + 1)].reshape(H, F + 1), w[-2 * H:].reshape(H, 2)
    if f is None:
        line[1], out[:, 1] = 0, 0
    else:
        for m in (line, a):
            m[:, F] += usual * m[:, f]
            m[:, f] = 0
    return w


def explore(per: int = 12, shares=(1.0, 0.5, 0.3, 0.2, 0.1)):
    from experiments.train_policy import Pool
    from ripple_lab import local_policy as lp
    from ripple_lab import osm
    from ripple_lab import world_fast as wf
    from ripple_lab.provenance import code_version

    pool = Pool([k for k, d in osm.districts().items() if d["split"] == "train"], per, 7171)
    learned = np.load(e4.POLICY)["weights"]
    H = 16
    rules = {"learned": learned, "learned, no gates": without(learned, None),
             **{f"learned, blind to {n}": without(learned, f, u) for f, (n, u) in enumerate(zip(lp.NAMES, (0, 0.1, 0.1, 0.3, 0, 0, 0.3, 1)))},
             "guidance 1, smooth 0.8": lp.marginal(1.0, 0.8, H), "guidance 4, smooth 0.8": lp.marginal(4.0, 0.8, H),
             **{k: lp.line(hidden=H, **o) for k, o in LOOKED_AT.items()}}
    if MIXED.exists():
        rules["learned, mixed drivers"] = np.load(MIXED)["weights"]
    W = np.stack(list(rules.values())).astype(np.float32)
    out = {"code": code_version(), "days": len(pool.items), "shares": {}}
    for share in shares:
        for x in pool.items:
            x[1]["share"] = share
        pool.J0 = np.array([wf.rollout(p, a, s)[0].sum() for _, p, a, s in pool.items])
        r = np.array([pool.score(k, W) for k in range(len(pool.items))])
        J0 = pool.J0
        bad = J0 >= np.quantile(J0, 0.9)
        rel = lambda m, i: float((r[m, i] * J0[m]).sum() / J0[m].sum() - 1)  # noqa: E731
        out["shares"][str(share)] = {"nothing_veh_h": float(J0.sum()), "nothing_worst_tenth_veh_h": float(J0[bad].sum()), "rules": {
            n: {"total": rel(J0 > 0, i), "ordinary_90": rel(~bad, i), "worst_tenth": rel(bad, i),
                "worse": int((r[:, i] > 1.05).sum()), "better": int((r[:, i] < 0.95).sum())} for i, n in enumerate(rules)}}
        print(f"== {share:g} of the drivers look again", flush=True)
        for n, v in out["shares"][str(share)]["rules"].items():
            print(f"{n:28s} total {100 * v['total']:+6.1f} ordinary {100 * v['ordinary_90']:+6.1f} worst tenth {100 * v['worst_tenth']:+6.1f} "
                  f"worse {v['worse']} better {v['better']}", flush=True)
    path = Path("results/rule/explore.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


def run(split, days, first, city, switch, formulas, workers=14, learned=("local rule", "mixed rule")):
    """Rows of e4.play, the formulas under their own names."""
    rows = e4.play(split, ("nothing", *learned, "formula"), days, city, {"formula": list(formulas.values())}, workers, first, switch=switch)
    names = list(formulas)
    for r in rows:
        if r["controller"] == "formula":
            r["controller"], r["option"] = names[r["option"]], 0
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["explore", "run"])
    p.add_argument("--split", default="held-out")
    p.add_argument("--days", type=int, default=16)
    p.add_argument("--first", type=int, default=16, help="E4 used days 0 to 15")
    p.add_argument("--set", default="first", choices=list(SETS))
    p.add_argument("--cities", default="unsim,uxsim")
    p.add_argument("--switch", default=",".join(map(str, SWITCH)))
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    if a.what == "explore":
        return explore()
    learned, formulas = SETS[a.set]
    pairs = [(x, y) for i, x in enumerate((*formulas, "mixed rule")) for y in (*learned, *list(formulas)[:i]) if x != y]
    for city in a.cities.split(","):
        for switch in map(float, a.switch.split(",")):
            t0 = time.time()
            rows = run(a.split, a.days, a.first, city, switch, formulas, a.workers, learned)
            t, J, days, draws = e4.table(rows)
            print(f"== {a.split} {city}, {switch:g} of the drivers look again; doing nothing: "
                  f"{sum(J['nothing'][k]['J'] for k in days):.0f} veh-h, {len(days) - t['nothing']['days_that_clear']} days lock", flush=True)
            e4.show(t)
            print(f"{time.time() - t0:.0f} s", flush=True)
            if a.record:
                from ripple_lab.provenance import code_version

                against = {f"{x} against {y}": e4.against(J, days, draws, x, y) for x, y in pairs}
                for k, v in against.items():
                    print(k, v)
                path = Path("results/rule") / f"{a.split}_{city}_switch{switch:g}{'' if a.first == 16 else f'-from{a.first}'}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"code": code_version(), "split": a.split, "first": a.first, "city": city, "switch": switch, "formulas": formulas,
                                            "table": t, "against": against, "rows": rows}, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
