"""Moving jams (Phase 2, L0): the inverted-lambda link model of van der Gun,
Pel and van Arem (2017), as UNsim's ``drop="moving"`` (docs/moving-jams-plan.md).

1. Diagnostic: the M3 setup (a 10 km three-lane chain with E1's freeway class,
   the last 0.5 km piece fully closed from minute 10 to 15, inflow q_D =
   1,800 veh/h/lane) under no drop, ``drop="ltm"`` and ``drop="moving"``.
2. Known answers M2-M11 as measured (the pass/fail checks are in
   tests/test_moving_jams.py; this records the values).
3. E1 and the route-choice scenarios: ``drop="ltm"`` against ``drop="moving"``.
4. Sensitivity to the coasting density (decision 2 of the plan), with the
   tail speeds of growing jams at and below capacity (section 9).

Run from lab/:  python -m experiments.moving_jams
Writes results/moving_jams/ (JSON and a time-space figure).
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ripple_lab import scenario as spec
from ripple_lab.engine_unsim import Engine
from ripple_lab.jam_scenarios import (CAP, JAM, K_C, K_D, K_J, Q_D, SPEED, W_D, closure_chain, crossings, density,
                                      front_speed, head_speed, lane_drop_chain, merge_chain)
from ripple_lab.provenance import code_version

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / "results" / "moving_jams"
SCEN = LAB / "scenarios"
DT = 10.0  # s
HORIZON_S = 3600.0
LANES = 3
REPORT_MIN = (9, 10, 12, 15, 16, 18, 20, 25, 30, 40, 50, 59)
MODES = {"none": None, "ltm": "ltm", "moving": "moving"}
COASTING = (30.0, 40.0, 60.0)  # veh/km/lane on E1's class; 20 (-50%) equals k_C, outside the model


def jam_extent(k: np.ndarray, ends: np.ndarray) -> list[dict | None]:
    """Per step: the stretch (km) from the most upstream to the most
    downstream piece above critical density, and the vehicles in it above
    the free-flow density of the inflow (q_D / u). None without any piece
    above critical density. The stretch can hold several jams, or a jam and
    the congested queue behind it."""
    length = np.diff(np.concatenate([[0.0], ends]))
    out = []
    for s in range(k.shape[1]):
        hot = np.nonzero(k[:, s] > K_C + 1e-6)[0]
        if hot.size == 0:
            out.append(None)
            continue
        lo, hi = int(hot.min()), int(hot.max())
        excess = float(((k[lo:hi + 1, s] - K_D) * length[lo:hi + 1]).sum() * LANES)
        out.append({"congested_from_km": float(ends[lo] - length[lo]), "congested_to_km": float(ends[hi]),
                    "excess_veh": excess})
    return out


def diagnostic() -> dict:
    eng = Engine(closure_chain(), DT, horizon_s=HORIZON_S)
    res, maps = {}, {}
    for label, drop in MODES.items():
        run = eng.run(drop=drop)
        k, centres = density(eng, run)
        ends = centres + 0.25
        ext = jam_extent(k, ends)
        res[label] = {
            "tts_veh_h": run.metrics["total_time_spent_veh_h"],
            "jam_by_minute": {str(m): ext[int(round(60 * m / DT))] for m in REPORT_MIN},
            "outflow_veh_h_by_5min": {f"{a}-{a + 5}": run.link_outflow_veh_h("A", a, a + 5) for a in range(15, 60, 5)},
            "last_step_with_jam_min": max((s * DT / 60 for s, e in enumerate(ext) if e), default=None),
        }
        maps[label] = (k, ends)
    _figure(maps)
    return {"setup": {"length_km": 10.0, "piece_km": 0.5, "lanes": LANES, "dt_s": DT, "horizon_s": HORIZON_S,
                      "closure": "last piece, lanes_open 0, minutes 10-15", "inflow_veh_h": Q_D * LANES,
                      "free_speed_kmh": SPEED, "lane_capacity": CAP, "jam_density": JAM, "capacity_drop": 0.1,
                      "jam_rule": f"piece density above k_C = {K_C:g} veh/km/lane"},
            "expected_moving": {"head_speed_kmh": -W_D, "outflow_veh_h": Q_D * LANES},
            "results": res}


def _jam(inflow_lane: float, dt: float = DT, cell: float = 0.5, share: float | None = None):
    sc = closure_chain(inflow_lane, cell_km=cell)
    if share is not None:
        sc["physics"]["coasting_density"] = share
    eng = Engine(sc, dt, horizon_s=HORIZON_S)
    return eng, eng.run(drop="moving")


def _tail_speed(eng, run, k_s: float, k_in: float = K_C) -> float:
    """Speed of a growing jam's tail (km/h), between km 1 and 8: where density
    rises through the middle of the inflow's and the coasting density."""
    k, centres = density(eng, run)
    return front_speed(crossings(k, (k_in + k_s) / 2, int(10 * 60 / DT), down=False), centres, DT, 1.0, 8.0)


def known_answers() -> dict:
    out = {}
    lane = Engine(lane_drop_chain(), DT, horizon_s=5400.0)
    out["M2_lane_drop_discharge_veh_h"] = {d: lane.run(drop=d).link_outflow_veh_h("B", 30, 60) for d in ("ltm", "moving")}
    out["M2_target_veh_h"] = 0.9 * 2 * CAP
    eng, run = _jam(Q_D)
    out["M3_head_speed_kmh"] = {"measured": head_speed(eng, run, DT), "theory": -W_D}
    out["M4_head_outflow_veh_h"] = {"measured": run.link_outflow_veh_h("A", 20, 50), "theory": Q_D * LANES}
    k, _ = density(eng, run)
    excess = np.where(k > K_C, (k - K_D) * 0.5 * LANES, 0.0).sum(axis=0)[120:241]
    out["M5_jam_vehicles_min_20_40"] = {"min": float(excess.min()), "max": float(excess.max()),
                                        "max_relative_change": float(np.abs(excess / excess[0] - 1).max())}
    eng6, run6 = _jam(1200.0)
    k6, _ = density(eng6, run6)
    jammed = (k6 > K_C).any(axis=0)
    gone = 90 + int(np.argmax(~jammed[90:]))
    s = 1200.0 / (K_J - 12.0)
    out["M6_lifetime_after_reopening_min"] = {"measured": (gone - 90) * DT / 60, "theory": s * 5.0 / (W_D - s)}
    eng7, run7 = _jam(CAP)
    out["M7_tail_speed_kmh"] = {"measured": _tail_speed(eng7, run7, 40.0), "theory": (CAP - 1500.0) / (K_C - 40.0)}
    m9 = {}
    for dt, cell in ((10.0, 0.5), (5.0, 0.5), (5.0, 0.25)):
        e, r = _jam(Q_D, dt, cell)
        m9[f"dt {dt:g} s, piece {cell:g} km"] = {"head_speed_kmh": head_speed(e, r, dt),
                                                 "tts_veh_h": r.metrics["total_time_spent_veh_h"]}
    out["M9_discretisation"] = m9
    em = Engine(merge_chain(), DT, horizon_s=HORIZON_S)
    m10 = {}
    for d in ("ltm", "moving"):
        rm = em.run(drop=d)
        ramp = em.index[em.pieces["R"][-1].name]
        last_a = em.index[em.pieces["A"][-1].name]
        ramp_out = np.diff(rm.dep[ramp]) / DT * 3600
        a_out = np.diff(rm.dep[last_a]) / DT * 3600
        last = int(np.nonzero(ramp_out > 1e-6)[0].max())
        km, cm = density(em, rm)
        level = (K_D + float(km[-1, last])) / 2
        try:
            speed = front_speed(crossings(km, level, last), cm, DT, 1.0, 5.0)
        except ValueError:
            speed = None
        # the front where density falls through the middle of the queue's and
        # k_D: a detaching head under "moving"; under "ltm" an unloading wave
        # inside a queue that stays at the merge (see the merge piece's density)
        m10[d] = {"last_ramp_step": last, "merge_outflow_veh_h_around_it": a_out[last - 2:last + 4].tolist(),
                  "queue_density": float(km[-1, last]), "front_speed_kmh": speed,
                  "merge_piece_density_10_min_later": float(km[-1, last + 60]),
                  "tts_veh_h": rm.metrics["total_time_spent_veh_h"]}
    out["M10_merge_detachment"] = m10
    return out


def corridors() -> dict:
    out = {}
    raw = json.loads((SCEN / "e1_corridor.json").read_text())
    for v in (None, "incident"):
        e = Engine(spec.from_dict(raw, v))
        runs = {d: e.run(drop=d) for d in ("ltm", "moving")}
        out[f"e1_{v or 'normal'}"] = {d: {"tts_veh_h": r.metrics["total_time_spent_veh_h"],
                                          "link_steps_at_discharge_rate": int(r.dropped.sum())}
                                      for d, r in runs.items()}
    for name, v in (("two_routes.json", None), ("braess_dynamic.json", "bridge")):
        sc = copy.deepcopy(spec.load(SCEN / name, v))
        sc.setdefault("physics", {})["capacity_drop"] = 0.1
        e = Engine(sc)
        out[name.removesuffix(".json")] = {d: {"tts_veh_h": e.run(drop=d).metrics["total_time_spent_veh_h"]}
                                           for d in ("ltm", "moving")}
    return out


def sensitivity() -> dict:
    out = {}
    raw = json.loads((SCEN / "e1_corridor.json").read_text())
    for k_s in COASTING:
        share = (k_s - K_C) / (JAM - K_C)  # from critical to jam density
        row = {"share_from_critical_to_jam_density": share}
        for v in (None, "incident"):
            r = copy.deepcopy(raw)
            r["physics"]["coasting_density"] = share
            row[f"e1_{v or 'normal'}_tts_veh_h"] = Engine(spec.from_dict(r, v)).run(drop="moving").metrics[
                "total_time_spent_veh_h"]
        e7, r7 = _jam(CAP, share=share)
        q_s = W_D * (K_J - k_s)
        row["m7_tail_speed_kmh"] = {"measured": _tail_speed(e7, r7, k_s), "theory": (CAP - q_s) / (K_C - k_s)}
        # below capacity the tail shock is slower than the fastest backward speed (plan section 9, F1)
        e8, r8 = _jam(1900.0, share=share)
        row["tail_speed_inflow_1900_kmh"] = {"measured": _tail_speed(e8, r8, k_s, 1900.0 / SPEED),
                                             "theory": (1900.0 - q_s) / (1900.0 / SPEED - k_s)}
        out[f"k_S {k_s:g} veh/km/lane"] = row
    out["note"] = "k_S = 20 veh/km/lane (-50%) equals the critical density, where the coasting state no longer bounds the backward shock speed; -25% is reported instead"
    return out


def _figure(maps: dict) -> None:
    fig, axes = plt.subplots(1, len(maps), figsize=(5 * len(maps), 4), sharey=True)
    titles = {"none": "no drop", "ltm": 'drop="ltm"', "moving": 'drop="moving"'}
    for ax, (label, (k, ends)) in zip(axes, maps.items()):
        t = np.arange(k.shape[1] + 1) * DT / 60
        x = np.concatenate([[0.0], ends])
        im = ax.pcolormesh(t, x, k, cmap="magma_r", vmin=0, vmax=JAM, shading="flat")
        ax.set_title(titles[label])
        ax.set_xlabel("minute")
    axes[0].set_ylabel("km along the chain")
    fig.colorbar(im, ax=axes, label="veh/km/lane")
    fig.savefig(OUT / "fig_closure_chain.png", dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {"code": code_version(), "date": time.strftime("%Y-%m-%d")}
    parts = {"diagnostic": ("closure chain under no drop, drop='ltm' and drop='moving'", diagnostic),
             "known_answers": ("known answers M2-M11, measured", known_answers),
             "corridors": ("E1 and route choice: drop='ltm' against drop='moving'", corridors),
             "sensitivity": ("coasting density sensitivity", sensitivity)}
    for name, (title, fn) in parts.items():
        t0 = time.perf_counter()
        data = fn()
        (OUT / f"{name}.json").write_text(json.dumps({"experiment": f"moving jams: {title}", **meta, **(
            data if name == "diagnostic" else {"results": data})}, indent=2))
        print(f"{name}: {time.perf_counter() - t0:.0f} s")
        print(json.dumps(data if name != "diagnostic" else {k: {"tts": v["tts_veh_h"]} for k, v in
                                                             data["results"].items()}, indent=1)[:3000])


if __name__ == "__main__":
    main()
