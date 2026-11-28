"""Draw the Phase 0 scenarios straight from their specification files.

Every element in the figure comes from scenarios/*.json through the loader, so
the picture is a check that the files say what we think they say.

Run from lab/:  python -m experiments.p0_scenarios
Writes results/p0/fig_scenarios.png.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

from ripple_lab import scenario as spec

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / "results" / "p0" / "fig_scenarios.png"


def draw_static(ax, sc: dict) -> None:
    xy = {n["node_id"]: (n["x_coord"], n["y_coord"]) for n in sc["node"]}
    lever_links = {l["link_id"] for l in sc.get("levers", [])}
    for link in sc["link"]:
        (x0, y0), (x1, y1) = xy[link["from_node_id"]], xy[link["to_node_id"]]
        cost = link["rpl_cost"]
        lever = link["link_id"] in lever_links
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14,
                                     shrinkA=14, shrinkB=14, lw=2.5 if lever else 1.4,
                                     color="#c8641e" if lever else "0.35"))
        label = f"{cost['a']:g} + {cost['b']:g}x/{link['capacity'] * link['lanes']:g}"
        vertical = abs(x1 - x0) < 1e-9
        ax.text((x0 + x1) / 2 + (0.1 if vertical else 0.0), (y0 + y1) / 2 + (0.0 if vertical else 0.12), label,
                fontsize=8, ha="left" if vertical else "center", va="center",
                color="#c8641e" if lever else "0.2")
    for node, (x, y) in xy.items():
        ax.plot(x, y, "o", ms=20, color="white", mec="0.3")
        ax.text(x, y, node, ha="center", va="center", fontsize=10)
    d = sc["demand"][0]
    ax.set_title(f"{sc['name']}: {d['veh_h']:,.0f} trips {d['origin_node_id']}->{d['destination_node_id']}\n"
                 "orange = levers (bridge capacity, closure)", fontsize=9)
    ax.set_xlim(-0.4, 2.4)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_corridor(ax, sc: dict, cs: spec.CorridorScenario) -> None:
    c = cs.corridor
    L = c.cell_km
    for i, lanes in enumerate(c.lanes):
        ax.add_patch(plt.Rectangle((i * L, -lanes * 0.06), L * 0.98, lanes * 0.12,
                                   color="#9aa5b1", ec="white", lw=0.5))
    loops_colour = ["#c8641e", "#7f3c8d"]
    for k, loop in enumerate(cs.speed_loops):
        for cell in loop.area:
            ax.add_patch(plt.Rectangle((cell * L, 0.22), L * 0.98, 0.06, color=loops_colour[k]))
        for cell in loop.measure:
            ax.plot((cell + 0.5) * L, 0.33, "v", color=loops_colour[k], ms=6)
    for ramp in c.on_ramps:
        x = ramp.cell * L
        ax.annotate("", xy=(x, -0.2), xytext=(x - 0.5, -0.55),
                    arrowprops=dict(arrowstyle="-|>", color="0.3", lw=1.2))
        ax.text(x - 0.55, -0.68, f"on-ramp\nstore {ramp.max_queue:g}", fontsize=7, ha="center", va="top")
    for off in c.off_ramps:
        x = (off.cell + 1) * L
        ax.annotate("", xy=(x + 0.5, 0.6), xytext=(x, 0.2),
                    arrowprops=dict(arrowstyle="-|>", color="0.3", lw=1.2))
        ax.text(x + 0.55, 0.64, f"exit {off.split:.0%}", fontsize=7, ha="center", va="bottom")
    for name, variant in (("incident", "incident"),):
        for inc in spec.to_corridor(spec.load(LAB / "scenarios" / "e1_corridor.json", variant)).incidents:
            x = (inc.cell + 0.5) * L
            ax.plot(x, 0, "X", color="#d0021b", ms=12)
            ax.text(x, -0.3, f"incident variant\nmin {inc.start_s / 60:g}-{inc.end_s / 60:g}\n"
                    f"{inc.lanes_open} lane open", fontsize=7, ha="center", va="top", color="#d0021b")
    drop = next(i for i, l in enumerate(c.lanes) if l < c.lanes[0])
    ax.text(drop * L, -0.32, f"lane drop\n{c.lanes[0]}->{c.lanes[drop]}", fontsize=7, ha="center", va="top")
    ax.text(0, 0.42, "bars above the road: speed-limit levers (triangles: where each loop measures)",
            fontsize=7, color="0.3")
    ax.set_xlim(-1, len(c.lanes) * L + 1)
    ax.set_ylim(-1.0, 0.9)
    ax.set_xlabel("km")
    ax.set_yticks([])
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"{sc['name']}: {len(c.lanes)} cells of {L:g} km, capacity drop {c.capacity_drop:.0%}, "
                 f"{len(sc['levers'])} levers", fontsize=9)


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    braess = spec.load(LAB / "scenarios" / "braess.json")
    corridor = spec.load(LAB / "scenarios" / "e1_corridor.json")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.2), dpi=150, gridspec_kw={"width_ratios": [1, 2.6]})
    draw_static(a1, braess)
    draw_corridor(a2, corridor, spec.to_corridor(corridor))
    fig.suptitle("Phase 0 scenarios, drawn from their specification files", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT)
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
