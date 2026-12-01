"""E2b diagnosis: why ALINEA's effect on the E1 normal peak differs between
UNsim and SUMO (docs/e2b-sumo-capacity-drop.md, "Diagnosis").

Uses the saved SUMO runs (results/e2b/e2b_c_raw.json.gz, results/e2/e2_raw.json.gz)
and reruns UNsim (seconds) with the merge priority varied:

1. Mainline congestion maps and per-ramp releases, both engines.
2. ALINEA's effect in UNsim against the merge priority (mainline weight p),
   next to SUMO's measured effect.

Run from lab/:  python -m experiments.e2b_alinea_diagnosis   # about a minute
"""

from __future__ import annotations

import copy
import gzip
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.e1_metering import make_alinea
from ripple_lab import scenario as spec
from ripple_lab.engine_unsim import CorridorBridge, Engine
from ripple_lab.provenance import code_version

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / "results" / "e2b"
MAIN = ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"]
PRIORITIES = [0.75, 0.80, 0.83, 0.85, 0.87, 0.90, 0.95]


def unsim(variant, p, alinea):
    sc = copy.deepcopy(spec.load(LAB / "scenarios" / "e1_corridor.json", variant))
    sc["physics"]["merge_priority"] = p
    e = Engine(sc)
    kw = {"controller": CorridorBridge(e, spec.to_corridor(sc)).controller(make_alinea())} if alinea else {}
    r = e.run(drop="ltm", **kw)
    m = r.metrics
    return {"tts": m["total_time_spent_veh_h"], "road": m["road_veh_h"],
            "wait": m["ramp_queue_veh_h"] + m["origin_queue_veh_h"],
            "ramp_out": {k: [r.link_outflow_veh_h(k, t, t + 30) for t in range(0, 240, 30)] for k in ("R1", "R2", "R3")}}


def sumo_effect(runs, a, b):
    d = np.array([x["metrics"]["total_time_spent_veh_h"] for x in sorted(runs[a], key=lambda r: r["seed"])]) - \
        np.array([x["metrics"]["total_time_spent_veh_h"] for x in sorted(runs[b], key=lambda r: r["seed"])])
    w = np.array([x["metrics"]["waiting_to_enter_veh_h"] for x in sorted(runs[a], key=lambda r: r["seed"])]) - \
        np.array([x["metrics"]["waiting_to_enter_veh_h"] for x in sorted(runs[b], key=lambda r: r["seed"])])
    return {"net": float(d.mean()), "net_sd": float(d.std(ddof=1)), "waiting": float(w.mean())}


def main():
    sumo = json.load(gzip.open(OUT / "e2b_c_raw.json.gz", "rt"))["matrix"]["sumo"]
    out = {"code_version": code_version(), "priorities": PRIORITIES, "unsim": {}, "sumo": {}}
    for var, fam in ((None, "e1_normal"), ("incident", "e1_incident")):
        out["sumo"][fam] = {**sumo_effect(sumo, f"{fam}_alinea", f"{fam}_none"),
                            "none_waiting": float(np.mean([r["metrics"]["waiting_to_enter_veh_h"]
                                                           for r in sumo[f"{fam}_none"]])),
                            "ramp_out_none": {k: [float(np.mean([np.sum(r["series"][k]["out"][t:t + 30]) * 2
                                                                  for r in sumo[f"{fam}_none"]])) for t in range(0, 240, 30)]
                                              for k in ("R1", "R2", "R3")}}
        rows = []
        for p in PRIORITIES:
            n, a = unsim(var, p, False), unsim(var, p, True)
            rows.append({"p": p, "none_tts": n["tts"], "none_wait": n["wait"], "alinea_net": a["tts"] - n["tts"],
                         "alinea_road": a["road"] - n["road"], "alinea_wait": a["wait"] - n["wait"],
                         "ramp_out_none": n["ramp_out"]})
            print(f"{fam:12s} p {p:.2f}: no-control waiting {n['wait']:6.0f}  ALINEA net {a['tts'] - n['tts']:+6.0f} "
                  f"(road {a['road'] - n['road']:+6.0f}, waiting {a['wait'] - n['wait']:+5.0f})", flush=True)
        out["unsim"][fam] = rows
        s = out["sumo"][fam]
        print(f"{fam:12s} SUMO: no-control waiting {s['none_waiting']:6.0f}  ALINEA net {s['net']:+6.0f} ± {s['net_sd']:.0f}")
    with open(OUT / "e2b_alinea_diagnosis.json", "w", newline="\n") as f:
        json.dump(out, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for i, fam in enumerate(("e1_normal", "e1_incident")):
        rows, s = out["unsim"][fam], out["sumo"][fam]
        p = [r["p"] for r in rows]
        ax[i].plot(p, [r["alinea_net"] for r in rows], "o-", color="C0", label="UNsim: ALINEA net effect")
        ax[i].axhspan(s["net"] - 2 * s["net_sd"], s["net"] + 2 * s["net_sd"], color="C2", alpha=0.15,
                      label="SUMO with drop: mean ± 2 sd")
        ax[i].axhline(s["net"], color="C2")
        ax[i].axhline(0, color="k", lw=0.6)
        ax[i].axvline(0.75, color="k", ls=":", lw=1, label="E1's merge priority (0.75)")
        ax2 = ax[i].twinx()
        ax2.plot(p, [r["none_wait"] for r in rows], "s--", color="C7", ms=4, label="UNsim no-control ramp waiting")
        ax2.axhline(s["none_waiting"], color="C7", ls=":", lw=1)
        ax2.set_ylabel("no-control ramp waiting (veh-h; dotted: SUMO)", color="C7")
        ax[i].set(xlabel="merge priority p (mainline weight p/(1-p) vs ramp 1)", ylabel="ALINEA − no control (veh-h)",
                  title=fam.replace("_", " "))
        h1, l1 = ax[i].get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax[i].legend(h1 + h2, l1 + l2, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig_e2b_alinea_merge_priority.png", dpi=130)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
