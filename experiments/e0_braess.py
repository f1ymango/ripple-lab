"""E0: can the ripple scan find Braess's paradox where we know it exists?

Part 1 scans every lever on the textbook Braess network under user
equilibrium (UE) and system optimum (SO) routing.
Part 2 sweeps total demand and bridge cost, recording when closing the bridge
lowers total travel time under UE. It shows that whether a road is
"paradoxical" depends on how busy the network is.

Run from lab/:  python -m experiments.e0_braess
Writes results/e0/e0_braess.json (regenerate; never hand-edit).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ripple_lab.assignment import solve
from ripple_lab.examples import braess
from ripple_lab.provenance import code_version
from ripple_lab.ripple import scan

OUT = Path(__file__).resolve().parents[1] / "results" / "e0" / "e0_braess.json"
FIG = OUT.with_name("fig_e0_closure_effect.png")
DEMANDS = [250 * k for k in range(1, 49)]  # 250 .. 12000 trips
BRIDGE_COSTS = [0.0, 5.0, 10.0, 20.0, 40.0]
CAPACITY_FACTOR = 1.1
REL_TOL = 1e-6


def plot_sweep(sweep: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    for b in BRIDGE_COSTS:
        rows = [r for r in sweep if r["bridge_b"] == b]
        ax.plot([r["demand"] for r in rows], [r["closure_change_pct"] for r in rows],
                marker="o", ms=3, lw=1.6, label=f"bridge cost {b:g}*x/4000 min")
    ax.axhline(0, color="0.3", lw=0.8)
    ax.axhspan(-30, 0, color="tab:green", alpha=0.07)
    ax.text(250, -28, "closing the bridge HELPS (Braess)", color="tab:green", fontsize=9)
    ax.text(250, 140, "closing the bridge HURTS", color="tab:red", fontsize=9)
    ax.set_ylim(-30, 160)
    ax.set_xlabel("total demand (trips)")
    ax.set_ylabel("change in total travel time\nwhen the bridge is closed (%)")
    ax.set_title("E0: the same road helps, hurts or does nothing, depending on demand")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG)
    plt.close(fig)


def effect_record(e) -> dict:
    return {
        "link": e.link_id,
        "lever": e.lever,
        "instant_dJ": e.instant,
        "adapted_dJ": e.adapted,
        "spillover": e.spillover,
        "counter_intuitive": e.counter_intuitive,
        "footprint": e.footprint,
        "note": e.note,
    }


def main() -> None:
    net = braess()
    part1 = {}
    for behaviour in ("ue", "so"):
        base = solve(net, behaviour)
        part1[behaviour] = {
            "total_travel_time": base.total_travel_time,
            "relative_gap": base.relative_gap,
            "effects": [effect_record(e) for e in scan(net, behaviour, CAPACITY_FACTOR, REL_TOL)],
        }

    sweep = []
    for b in BRIDGE_COSTS:
        for q in DEMANDS:
            with_bridge = braess(demand=q, bridge_b=b)
            ue = solve(with_bridge, "ue").total_travel_time
            so = solve(with_bridge, "so").total_travel_time
            no_bridge = solve(with_bridge.without_link("A-B"), "ue").total_travel_time
            sweep.append({
                "demand": q,
                "bridge_b": b,
                "J_ue": ue,
                "J_so": so,
                "J_ue_without_bridge": no_bridge,
                "price_of_anarchy": ue / so,
                "closure_helps": no_bridge < ue * (1 - REL_TOL),
                "closure_change_pct": 100 * (no_bridge - ue) / ue,
            })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "experiment": "E0",
        "question": "Does the ripple scan detect Braess's paradox on the canonical network?",
        "parameters": {"capacity_factor": CAPACITY_FACTOR, "rel_tol": REL_TOL,
                       "demands": DEMANDS, "bridge_costs": BRIDGE_COSTS},
        "code_version": code_version(),
        "part1_scan": part1,
        "part2_sweep": sweep,
    }, indent=2) + "\n", newline="\n")
    plot_sweep(sweep)

    flagged = [(e["link"], e["lever"]) for e in part1["ue"]["effects"] if e["counter_intuitive"]]
    print(f"UE J = {part1['ue']['total_travel_time']:.1f}, SO J = {part1['so']['total_travel_time']:.1f}")
    print(f"UE counter-intuitive levers: {flagged}")
    print(f"SO counter-intuitive levers: "
          f"{[(e['link'], e['lever']) for e in part1['so']['effects'] if e['counter_intuitive']]}")
    for b in BRIDGE_COSTS:
        rows = [r for r in sweep if r["bridge_b"] == b and r["closure_helps"]]
        span = f"{rows[0]['demand']}-{rows[-1]['demand']}" if rows else "none"
        best = min((r["closure_change_pct"] for r in rows), default=0.0)
        print(f"bridge_b={b:>4}: closure helps at demand {span}; best change {best:.1f}%")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
