"""One day of one district, without control and under the supervisor, side by
side as a self-contained page (docs/e4-supervisor.md).

    python -m experiments.e4_playback --district rome-prati --day 130700 --out results/e4/playback.html"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments import e4
from ripple_lab import days as dy
from ripple_lab import supervisor as sv
from ripple_lab.rollout import Setting

PAGE = Path(__file__).with_name("e4_playback.html")


def record(d, day, out):
    """Per minute: how full each link is, vehicles inside, vehicles waiting to enter."""
    c = d.batch.one(Setting(dy.plant_level(day, d.dests, d.batch.dests), *(np.asarray(x) for x in out.applied[1:])))
    on = np.asarray(c.arr - c.dep)[::2]
    return {"full": np.round(on / d.g.store * 100).astype(int).tolist(), "inside": np.round(on.sum(1), 1).tolist(),
            "waiting": np.round(np.asarray(c.queue)[::2].sum(1), 1).tolist(), "J": round(out.J, 1)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--district", required=True)
    p.add_argument("--day", type=int, required=True)
    p.add_argument("--title", default="")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    d = sv.District(a.district)
    day = dy.draw(np.random.default_rng(a.day), d.net, d.r.od, e4.LEVEL, e4.INCIDENT)
    zero = sv.drive(d, day, sv.Nothing(d), seed=a.day)
    rule = np.load(e4.POLICY)["weights"]
    boss = sv.Supervisor(d, sv.Knowledge(d, day, seed=a.day), rule=rule, seed=a.day)
    out = sv.drive(d, day, boss, seed=a.day)
    at = {n["node_id"]: (n["x_coord"], n["y_coord"]) for n in d.sc["node"]}
    links = [[*at[l["from_node_id"]], *at[l["to_node_id"]], l["lanes"]] for l in d.sc["link"]]
    inc = day.note["incident"]
    data = {"district": a.district, "title": a.title or a.district, "links": links, "level": round(day.note["mean_level"], 2),
            "incident": inc and {"link": inc["link"], "from": 5 * inc["start"], "to": 5 * (inc["start"] + inc["periods"]), "open": inc["open"]},
            "runs": [record(d, day, zero), record(d, day, out)],
            "acts": [{"from": 5 * x["period"], "hold": x["hold"], "rule": any(y[0] == "rule" for y in x["actions"]),
                      "links": [[y[0], y[1], y[2]] for y in x["actions"] if y[0] != "rule"]} for x in out.log]}
    Path(a.out).write_text(PAGE.read_text(encoding="utf-8").replace("/*DATA*/null", json.dumps(data)), encoding="utf-8")
    print(a.district, a.day, "J", zero.J, "->", out.J, f"{100 * (out.J / zero.J - 1):+.1f}%")


if __name__ == "__main__":
    main()
