"""X3 of E4: how long the supervisor takes to decide, with nothing else running.

    python -m experiments.e4_latency --district hongkong-mongkok"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np

from experiments import e4
from ripple_lab import days as dy
from ripple_lab import supervisor as sv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--district", default="hongkong-mongkok")
    p.add_argument("--days", type=int, default=3)
    a = p.parse_args()
    from ripple_lab import osm
    from ripple_lab.provenance import code_version

    d = sv.District(a.district)
    rule = np.load(e4.POLICY)["weights"]
    first = e4.SEEDS["held-out"] + 100 * [k for k, x in osm.districts().items() if x["split"] == "held-out"].index(a.district)
    seconds = []
    for seed in range(first, first + a.days):
        day = dy.draw(np.random.default_rng(seed), d.net, d.r.od, e4.LEVEL, e4.INCIDENT)
        s = sv.Supervisor(d, sv.Knowledge(d, day, seed=seed), rule=rule, seed=seed)
        sv.drive(d, day, s, seed=seed)
        seconds += [x["seconds"] for x in s.log]
    out = {"district": a.district, "links": d.n, "levers": len(s.singles), "decisions": len(seconds), "median": float(np.median(seconds)),
           "slowest": max(seconds), "machine": platform.processor(), "code": code_version()}
    Path("results/e4/latency.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
