"""Ripple map v1.1: closure capacity, drop on, a "verify" flag, a fresh test.

Phase 1, L3. Plan, known answers and tolerances (declared before any SUMO
run): docs/ripple-map-v1-1.md. SUMO side as in v1 (E2's calibrated Krauss
type, 10 seeds; instant = replayed vehicle routes).

Run from lab/ with SUMO (SUMO_HOME):
    python -m experiments.ripple_map_v1_1            # about 3 hours on 12 processes
    python -m experiments.ripple_map_v1_1 --score    # rescore saved runs
Writes results/ripple_v1_1/.
"""

from __future__ import annotations

import copy
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from experiments import e2_engine_agreement as e2
from experiments import ripple_map_v1 as v1
from ripple_lab import ripple_dynamic as rd
from ripple_lab.engine_sumo import SumoEngine, VehicleType, version
from ripple_lab.provenance import code_version

OUT = e2.LAB / "results" / "ripple_v1_1"
SEEDS = v1.SEEDS
DEMAND_SCALE = 1.15
FLAG_RECALL = 0.8


def with_closure_capacity(sc: dict) -> dict:
    sc = copy.deepcopy(sc)
    sc.setdefault("physics", {})["closure_capacity"] = "fhwa_long_term"
    return sc


def scaled(sc: dict, f: float) -> dict:
    sc = copy.deepcopy(sc)
    for d in sc["demand"]:
        d["profile"]["veh_h"] = [v * f for v in d["profile"]["veh_h"]]
    return sc


def test_set() -> dict:
    """The fresh (held-out) set: the v1 networks at demand x 1.15, plus the
    E1 incident peak (lane-1 on M3 left out: the incident already closes
    M3, and in SUMO the two closures would shut every lane)."""
    out = {}
    for name, (sc, levers, ck) in v1.test_set().items():
        out[f"{name}_x{DEMAND_SCALE:g}"] = (with_closure_capacity(scaled(sc, DEMAND_SCALE)), levers, ck)
    sc = with_closure_capacity(e2.load("e1_corridor.json", "incident"))
    levers = [l for l in v1.test_set()["e1"][1] if l != ("lane-1", "M3")]
    out["e1_incident"] = (sc, levers, "3to2")
    return out


def v1_set() -> dict:
    """v1's set with v1.1's engine settings, rescored for continuity only."""
    return {name: (with_closure_capacity(sc), levers, ck) for name, (sc, levers, ck) in v1.test_set().items()}


# ---------------------------------------------------------------- UNsim
def run_unsim(ts) -> dict:
    out = {}
    for name, (sc, levers, _) in ts.items():
        m = rd.ripple_map(sc, levers, name, drop=True)
        out[name] = {"J_base": m.J_base, "levers": {}}
        for x in m.levers:
            out[name]["levers"][v1.lever_key(x.lever)] = {
                "flags": x.flags, "near_capacity": x.near_capacity,
                "verify": {mode: x.verify(mode) for mode in ("instant", "adapted")},
                **{mode: {"dJ": eff.dJ, "footprint": eff.footprint, "lag_min": {k: float(v) for k, v in eff.lag_min.items()},
                          "reach_km": eff.reach_km, "out_of_area_share": eff.out_of_area_share, "note": eff.note}
                   for mode, eff in (("instant", x.instant), ("adapted", x.adapted))}}
        print(f"  unsim {name}: {len(levers)} levers, J {m.J_base:.1f}", flush=True)
    return out


# ---------------------------------------------------------------- scoring (declared in docs/ripple-map-v1-1.md)
def rows_for(ts, uns, sumo) -> list[dict]:
    rows = []
    for name, (sc, levers, _) in ts.items():
        fixed = sc["behaviour"]["model"] == "fixed_splits"
        for lever in levers:
            key = v1.lever_key(lever)
            u = uns[name]["levers"][key]
            for mode in ("instant", "adapted"):
                if u[mode]["dJ"] is None:
                    continue
                smode = "adapted" if fixed else mode
                pert = {r["seed"]: r for r in sumo.get(name, {}).get(key, {}).get(smode, []) if "J" in r}
                base_ = {r["seed"]: r for r in sumo.get(name, {}).get("base", {}).get("adapted" if fixed else mode, [])
                         if "J" in r}
                seeds = sorted(pert.keys() & base_.keys())
                row = {"scenario": name, "lever": key, "mode": mode, "unsim_dJ": u[mode]["dJ"],
                       "verify": u["verify"][mode], "near_capacity": u["near_capacity"],
                       "failed_runs": len(SEEDS) - len(seeds)}
                if len(seeds) < 3:
                    rows.append({**row, "significant": False, "note": "fewer than 3 seeds ran"})
                    continue
                pert, base = [pert[s] for s in seeds], [base_[s] for s in seeds]
                d = np.array([p["J"] - b["J"] for p, b in zip(pert, base)])
                sfoot = rd.footprint(v1._mean_minutes(base), v1._mean_minutes(pert), float(d.mean()))
                a, b_ = v1._signed(u[mode]["footprint"]), v1._signed(sfoot)
                rows.append({**row, "sumo_dJ": float(d.mean()), "sumo_sd": float(d.std(ddof=1)),
                             "significant": bool(abs(d.mean()) > 2 * d.std(ddof=1)),
                             "same_sign": bool(np.sign(u[mode]["dJ"]) == np.sign(d.mean())),
                             "jaccard": len(a & b_) / len(a | b_) if (a | b_) else 1.0,
                             "below_threshold": bool(abs(u[mode]["dJ"]) <= rd.FOOT_ABS),
                             "unsim_footprint": list(u[mode]["footprint"]), "sumo_footprint": list(sfoot)})
    return rows


def _measures(rr):
    acc = float(np.mean([r["same_sign"] for r in rr])) if rr else float("nan")
    rho = float(spearmanr([r["unsim_dJ"] for r in rr], [r["sumo_dJ"] for r in rr]).statistic) if len(rr) > 2 else float("nan")
    jac = float(np.mean([r["jaccard"] for r in rr])) if rr else float("nan")
    return acc, rho, jac


def score(ts, uns, sumo) -> dict:
    rows = rows_for(ts, uns, sumo)
    checks = {}
    for mode in ("instant", "adapted"):
        sig = [r for r in rows if r["mode"] == mode and r["significant"]]
        conf = [r for r in sig if not r["verify"]]
        acc, rho, jac = _measures(conf)
        missed = [r for r in sig if r["below_threshold"]]  # SUMO sees an effect, UNsim (almost) none
        recall = float(np.mean([r["verify"] for r in missed])) if missed else float("nan")
        all_acc, all_rho, all_jac = _measures(sig)
        checks[mode] = {
            "n_levers": len([r for r in rows if r["mode"] == mode]), "n_significant": len(sig),
            "n_confident": len(conf), "n_flagged": len([r for r in rows if r["mode"] == mode and r["verify"]]),
            "sign_accuracy": acc, "sign_pass": bool(acc >= 0.8), "spearman": rho, "spearman_pass": bool(rho >= 0.7),
            "jaccard": jac, "jaccard_pass": bool(jac >= 0.5),
            "n_unsim_below_threshold": len(missed), "flag_recall": recall,
            "flag_pass": bool(not missed or recall >= FLAG_RECALL),
            "all_significant": {"sign_accuracy": all_acc, "spearman": all_rho, "jaccard": all_jac},
            "per_scenario": {name: dict(zip(("sign_accuracy", "spearman", "jaccard"),
                                            _measures([r for r in conf if r["scenario"] == name])),
                                        n=len([r for r in conf if r["scenario"] == name])) for name in ts}}
    met = all(checks[m][k] for m in checks for k in ("sign_pass", "spearman_pass", "jaccard_pass", "flag_pass"))
    return {"rows": rows, "checks": checks, "exit_test_met": met}


def figure(sc_, path, title):
    names = sorted({r["scenario"] for r in sc_["rows"]})
    colors = {n: f"C{i}" for i, n in enumerate(names)}
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
    for i, mode in enumerate(("instant", "adapted")):
        pts = [r for r in sc_["rows"] if r["mode"] == mode and "sumo_dJ" in r]
        for r in pts:
            ax[i].errorbar(r["sumo_dJ"], r["unsim_dJ"], xerr=2 * r["sumo_sd"],
                           fmt=("s" if r["verify"] else "o") if r["significant"] else "x",
                           mfc="none" if r["verify"] else colors[r["scenario"]],
                           color=colors[r["scenario"]], ms=5, alpha=0.8, capsize=0, lw=0.6)
        lim = max([1.0] + [max(abs(r["sumo_dJ"]), abs(r["unsim_dJ"])) for r in pts]) * 1.2
        ax[i].plot([-lim, lim], [-lim, lim], "k:", lw=0.8)
        ax[i].axhline(0, color="k", lw=0.5)
        ax[i].axvline(0, color="k", lw=0.5)
        ax[i].set_xscale("symlog", linthresh=50)
        ax[i].set_yscale("symlog", linthresh=50)
        c = sc_["checks"][mode]
        ax[i].set(xlabel="SUMO ΔJ (veh-h, mean of 10 seeds; bars ±2 sd)", ylabel="UNsim ΔJ (veh-h)",
                  title=f"{title}, {mode} ({c['n_confident']} confident significant)\n"
                        f"sign {c['sign_accuracy']:.0%}, ρ {c['spearman']:.2f}, "
                        f"Jaccard {c['jaccard']:.2f}, flag recall {c['flag_recall']:.0%}")
        ax[i].title.set_fontsize(10)
        for name, col in colors.items():
            ax[i].plot([], [], "o", color=col, label=name)
        ax[i].legend(fontsize=7)
    fig.text(0.5, 0.005, "filled = confident; open squares = flagged 'verify'; x = not significant in SUMO",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- SUMO closure discharge (reported, not tuned)
def _closure_job(job):
    up, open_, tau, seed, workdir = job
    sc = e2.lane_drop(up, up, 1800.0)
    sc["demand"][0]["profile"]["veh_h"] = [0.5 * 1450 * open_, 1.7 * 1450 * open_, 1.7 * 1450 * open_]
    sc["events"] = [{"event_id": "wz", "type": "lane_closure", "link_id": "D", "start_lr": 0, "end_lr": 2000,
                     "lanes_open": open_, "start_min": 0, "end_min": 100000}]
    se = SumoEngine(sc, VehicleType.for_jam(150, tau), horizon_s=150 * 60, workdir=workdir)
    r = se.run(seed)
    e = se.e
    last_u = e.pieces["U"][-1].name
    occ, qin = r.occupancy[last_u], r.outflow[last_u] * 60
    speed = np.where(occ > 0.1, qin / np.maximum(occ / 0.5, 1e-9), 100.0)
    queued = speed[:120] < 50
    on = np.nonzero(queued)[0]
    onset = int(on[0]) if len(on) else None
    q = r.outflow[e.pieces["D"][-1].name] * 60
    stay = [m for m in range(120) if onset is not None and queued[m] and m >= onset + 5]
    return {"up": up, "open": open_, "seed": seed, "onset_min": onset,
            "discharge_per_open_lane": float(q[stay].mean()) / open_ if len(stay) > 10 else float("nan"),
            "queued_minutes": len(stay)}


def closure_discharge(pool, cal) -> dict:
    jobs = [(up, op, cal["tau"][key], s, str(v1.WORK.parent / "ripple_v1_1" / f"wz_{up}{op}_{s}"))
            for up, op, key in ((3, 2, "3to2"), (2, 1, "2to1")) for s in (0, 1, 2)]
    rows = list(pool.map(_closure_job, jobs))
    out = {"rows": rows, "field_pc_h_per_lane": {"3to2": [1300, 1600, 1450], "2to1": [1200, 1800, 1400]}}
    for up, op, key in ((3, 2, "3to2"), (2, 1, "2to1")):
        out[key] = float(np.nanmean([r["discharge_per_open_lane"] for r in rows if r["up"] == up]))
    return out


# ---------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ts, old = test_set(), v1_set()
    raw = OUT / "ripple_v1_1_raw.json.gz"
    # the v1 module's resumable SUMO stage, pointed at v1.1's files
    v1.OUT, v1.PARTIAL, v1.ROUTES = OUT, OUT / "ripple_v1_1_partial.jsonl", OUT / "baseline_routes"
    cal = json.load(open(e2.OUT / "e2_calibration.json"))
    if "--score" not in sys.argv:
        print("unsim (fresh set)", flush=True)
        uns = run_unsim(ts)
        print("unsim (v1 set, continuity)", flush=True)
        uns_old = run_unsim(old)
        v1.WORK.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(e2.WORKERS) as pool:
            print("sumo closure discharge", flush=True)
            wz = closure_discharge(pool, cal)
            print(f"  3->2 {wz['3to2']:.0f}, 2->1 {wz['2to1']:.0f} veh/h per open lane", flush=True)
            print("sumo", flush=True)
            sumo = v1.run_sumo(pool, ts, cal)
        for runs in sumo.values():
            for modes in runs.values():
                for rr in modes.values():
                    for r in rr:
                        r.pop("routes", None)
        with gzip.open(raw, "wt", encoding="utf-8") as f:
            json.dump({"unsim": uns, "unsim_v1_set": uns_old, "sumo": sumo, "closure_discharge": wz, "tau": cal["tau"]}, f,
                      default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o)))
    with gzip.open(raw, "rt", encoding="utf-8") as f:
        d = json.load(f)
    if "--score" in sys.argv and v1.PARTIAL.exists():
        d["sumo"] = v1._grouped(v1._done())
    sc_ = score(ts, d["unsim"], d["sumo"])
    with gzip.open(v1.LAB / "results" / "ripple_v1" / "ripple_v1_raw.json.gz", "rt", encoding="utf-8") as f:
        sumo_v1 = json.load(f)["sumo"]
    sc_old = score(old, d["unsim_v1_set"], sumo_v1)
    for label, s in (("FRESH SET (exit test)", sc_), ("v1 set (continuity)", sc_old)):
        print(label)
        for mode, c in s["checks"].items():
            print(f"  {mode}: confident sign {c['sign_accuracy']:.2f} ({c['sign_pass']}), spearman {c['spearman']:.2f} "
                  f"({c['spearman_pass']}), jaccard {c['jaccard']:.2f} ({c['jaccard_pass']}); flag recall "
                  f"{c['flag_recall']:.2f} of {c['n_unsim_below_threshold']} ({c['flag_pass']}); "
                  f"{c['n_confident']} confident of {c['n_significant']} significant, {c['n_flagged']} flagged")
            print(f"     all significant: {c['all_significant']}")
            for name, p in c["per_scenario"].items():
                print(f"     {name}: {p}")
        print("  EXIT TEST MET:", s["exit_test_met"])
    print("closure discharge (SUMO, veh/h per open lane):", {k: d["closure_discharge"][k] for k in ("3to2", "2to1")})
    figure(sc_, OUT / "fig_ripple_v1_1_agreement.png", "fresh set")
    figure(sc_old, OUT / "fig_ripple_v1_1_v1_set.png", "v1 set")
    with open(OUT / "ripple_v1_1.json", "w", newline="\n") as f:
        json.dump({"experiment": "Ripple map v1.1 vs SUMO perturbation", "sumo": version(), "seeds": SEEDS,
                   "demand_scale": DEMAND_SCALE, "closure_discharge": d["closure_discharge"],
                   "fresh_set": sc_, "v1_set": sc_old, "unsim": d["unsim"], "unsim_v1_set": d["unsim_v1_set"],
                   "code_version": code_version()}, f, indent=1,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
