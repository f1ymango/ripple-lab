"""Ripple map v1: UNsim's map against brute-force SUMO perturbation.

Phase 1, L3; exit test "ripple map matches SUMO perturbation on the test
set". Design, known answers and tolerances (declared before any SUMO run):
docs/ripple-map-v1.md.

Run from lab/ with SUMO (SUMO_HOME):
    python -m experiments.ripple_map_v1            # about 1.5 hours on 12 processes
    python -m experiments.ripple_map_v1 --score    # rescore saved runs
Writes results/ripple_v1/.
"""

from __future__ import annotations

import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from experiments import e2_engine_agreement as e2
from ripple_lab import ripple_dynamic as rd
from ripple_lab.engine_sumo import SumoEngine, VehicleType, version
from ripple_lab.provenance import code_version

LAB = e2.LAB
OUT = LAB / "results" / "ripple_v1"
WORK = e2.WORK.parent / "ripple_v1"
SEEDS = list(range(10))


def two_lane(sc):
    return [l["link_id"] for l in sc["link"] if int(l.get("lanes", 1)) >= 2]


def test_set():
    """name -> (scenario dict, levers, E2 calibration key)."""
    out = {}
    for name, f, var, edit, closable in (
            ("two_routes", "two_routes.json", "multipoint", None, ["a1", "b1", "a2", "b2"]),
            ("daganzo", "daganzo_spillback.json", "multipoint", None, ["a1", "b1", "a2", "b2"]),
            ("braess", "braess_dynamic.json", "bridge_multipoint", e2.SB_LONGER,
             ["S-A1", "A1-A", "A-E", "S-B", "B-B1", "B1-E", "A-B"])):
        sc = e2.load(f, var, edit)
        levers = ([("lane-1", l) for l in two_lane(sc)] + [("lane+1", l["link_id"]) for l in sc["link"]]
                  + [("close", l) for l in closable])
        out[name] = (sc, levers, "2to1")
    sc = e2.load("e1_corridor.json")
    out["e1"] = (sc, [("lane-1", f"M{k}") for k in range(1, 9)] + [("lane+1", "M8"), ("lane-1@30", "M8")], "3to2")
    return out


def lever_key(lever):
    return f"{lever[0]} {lever[1]}"


# ---------------------------------------------------------------- SUMO jobs
def _minutes_sumo(run, sc):
    out = {k: (np.asarray(v["veh"]) / 60).tolist() for k, v in e2.sumo_series(run).items()}
    out[rd.ENTRY] = (np.asarray(run.waiting_series) / 60).tolist()
    return out


def _sumo_job(job):
    name, key, mode, sc, tau, seed, routes, record = job
    try:
        se = SumoEngine(sc, VehicleType.for_jam(150, tau),
                        workdir=str(WORK / f"{name}_{key}_{mode}_{seed}".replace(" ", "_")))
        r = se.run(seed, record_routes=record, routes=routes)
    except Exception as exc:  # recorded, not fatal: one bad run must not lose the rest
        return {"name": name, "lever": key, "mode": mode, "seed": seed, "error": str(exc)[-500:]}
    return {"name": name, "lever": key, "mode": mode, "seed": seed, "J": r.metrics["total_time_spent_veh_h"],
            "minutes": _minutes_sumo(r, sc), "routes": r.routes if record else None,
            "teleports": r.metrics["teleports"], "collisions": r.metrics["collisions"], "seconds": r.seconds}


PARTIAL = OUT / "ripple_v1_partial.jsonl"
ROUTES = OUT / "baseline_routes"


def _done() -> dict:
    out = {}
    if PARTIAL.exists():
        for line in PARTIAL.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            out[(r["name"], r["lever"], r["mode"], r["seed"])] = r
    return out


def _save(r) -> None:
    with open(PARTIAL, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({k: v for k, v in r.items() if k != "routes"},
                           default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")


def run_sumo(pool, ts, cal) -> dict:
    """All SUMO runs, saved line by line so an interrupted run resumes."""
    OUT.mkdir(parents=True, exist_ok=True)
    ROUTES.mkdir(parents=True, exist_ok=True)
    done = _done()

    def todo(jobs):
        return [j for j in jobs if (j[0], j[1], j[2], j[5]) not in done]

    def log(r):
        msg = f"J {r['J']:.1f} ({r['seconds']:.0f} s)" if "J" in r else f"FAILED {r['error'][-160:]}"
        print(f"  sumo {r['name']} {r['lever']} {r['mode']} seed {r['seed']}: {msg}", flush=True)

    # baselines (adapted; DUO scenarios record routes, kept on disk for the instant runs)
    jobs = [(name, "base", "adapted", sc, cal["tau"][ck], s, None, sc["behaviour"]["model"] != "fixed_splits")
            for name, (sc, _, ck) in ts.items() for s in SEEDS]
    for r in pool.map(_sumo_job, todo(jobs)):
        if r.get("routes"):
            with gzip.open(ROUTES / f"{r['name']}_{r['seed']}.json.gz", "wt", encoding="utf-8") as f:
                json.dump(r["routes"], f)
        _save(r)
        done[(r["name"], r["lever"], r["mode"], r["seed"])] = r
        log(r)
    jobs = []
    for name, (sc, levers, ck) in ts.items():
        duo = sc["behaviour"]["model"] != "fixed_splits"
        tau = cal["tau"][ck]
        for s in SEEDS:
            routes = None
            if duo:
                with gzip.open(ROUTES / f"{name}_{s}.json.gz", "rt", encoding="utf-8") as f:
                    routes = {k: (v[0], v[1]) for k, v in json.load(f).items()}
                jobs.append((name, "base", "instant", sc, tau, s, routes, False))
            for lever in levers:
                psc = rd.perturb(sc, lever)
                jobs.append((name, lever_key(lever), "adapted", psc, tau, s, None, False))
                if duo and lever[0] != "close":
                    jobs.append((name, lever_key(lever), "instant", psc, tau, s, routes, False))
    for r in pool.map(_sumo_job, todo(jobs), chunksize=2):
        _save(r)
        done[(r["name"], r["lever"], r["mode"], r["seed"])] = r
        log(r)
    return _grouped(done)


def _grouped(done: dict) -> dict:
    res: dict = {}
    for (name, key, mode, seed), r in done.items():
        res.setdefault(name, {}).setdefault(key, {}).setdefault(mode, []).append(r)
    return res


# ---------------------------------------------------------------- UNsim
def run_unsim(ts) -> dict:
    out = {}
    for name, (sc, levers, _) in ts.items():
        m = rd.ripple_map(sc, levers, name)
        out[name] = {"J_base": m.J_base, "levers": {}}
        for x in m.levers:
            out[name]["levers"][lever_key(x.lever)] = {
                "flags": x.flags,
                **{mode: {"dJ": eff.dJ, "footprint": eff.footprint, "lag_min": {k: float(v) for k, v in eff.lag_min.items()},
                          "reach_km": eff.reach_km, "out_of_area_share": eff.out_of_area_share, "note": eff.note}
                   for mode, eff in (("instant", x.instant), ("adapted", x.adapted))}}
        print(f"  unsim {name}: {len(levers)} levers", flush=True)
    return out


# ---------------------------------------------------------------- scoring
def _mean_minutes(runs):
    """Per link: vehicle-hours per minute, averaged over seeds."""
    out = {}
    for k in runs[0]["minutes"]:
        arrs = [np.asarray(r["minutes"][k]) for r in runs]
        n = min(len(a) for a in arrs)
        out[k] = np.mean([a[:n] for a in arrs], axis=0)
    return out


def _signed(foot):
    return {(k, int(np.sign(v))) for k, v in foot.items()}


def score(ts, uns, sumo) -> dict:
    rows = []
    for name, (sc, levers, _) in ts.items():
        fixed = sc["behaviour"]["model"] == "fixed_splits"
        for lever in levers:
            key = lever_key(lever)
            for mode in ("instant", "adapted"):
                u = uns[name]["levers"][key][mode]
                if u["dJ"] is None:
                    continue
                smode = "adapted" if fixed else mode
                pert = {r["seed"]: r for r in sumo[name].get(key, {}).get(smode, []) if "J" in r}
                base_ = {r["seed"]: r for r in sumo[name]["base"]["adapted" if fixed else mode] if "J" in r}
                seeds = sorted(pert.keys() & base_.keys())
                failed = len(SEEDS) - len(seeds)
                if len(seeds) < 3:
                    rows.append({"scenario": name, "lever": key, "mode": mode, "unsim_dJ": u["dJ"], "failed_runs": failed,
                                 "significant": False, "note": "fewer than 3 seeds ran"})
                    continue
                pert, base = [pert[s] for s in seeds], [base_[s] for s in seeds]
                d = np.array([p["J"] - b["J"] for p, b in zip(pert, base)])
                bm, pm = _mean_minutes(base), _mean_minutes(pert)
                sfoot = rd.footprint(bm, pm, float(d.mean()))
                a, b_ = _signed(u["footprint"]), _signed(sfoot)
                jac = len(a & b_) / len(a | b_) if (a | b_) else 1.0
                rows.append({"scenario": name, "lever": key, "mode": mode, "unsim_dJ": u["dJ"], "failed_runs": failed,
                             "sumo_dJ": float(d.mean()), "sumo_sd": float(d.std(ddof=1)),
                             "significant": bool(abs(d.mean()) > 2 * d.std(ddof=1)),
                             "same_sign": bool(np.sign(u["dJ"]) == np.sign(d.mean())), "jaccard": jac,
                             "unsim_footprint": list(u["footprint"]), "sumo_footprint": list(sfoot),
                             "unsim_flags": uns[name]["levers"][key]["flags"]})
    checks = {}
    for mode in ("instant", "adapted"):
        sig = [r for r in rows if r["mode"] == mode and r["significant"]]
        acc = float(np.mean([r["same_sign"] for r in sig])) if sig else float("nan")
        rho = float(spearmanr([r["unsim_dJ"] for r in sig], [r["sumo_dJ"] for r in sig]).statistic) if len(sig) > 2 else float("nan")
        jac = float(np.mean([r["jaccard"] for r in sig])) if sig else float("nan")
        per = {}
        for name in ts:
            ss = [r for r in sig if r["scenario"] == name]
            per[name] = {"n": len(ss), "sign_accuracy": float(np.mean([r["same_sign"] for r in ss])) if ss else None,
                         "spearman": float(spearmanr([r["unsim_dJ"] for r in ss], [r["sumo_dJ"] for r in ss]).statistic)
                         if len(ss) > 2 else None,
                         "jaccard": float(np.mean([r["jaccard"] for r in ss])) if ss else None}
        checks[mode] = {"n_significant": len(sig), "n_levers": len([r for r in rows if r["mode"] == mode]),
                        "sign_accuracy": acc, "sign_pass": bool(acc >= 0.8), "spearman": rho,
                        "spearman_pass": bool(rho >= 0.7), "jaccard": jac, "jaccard_pass": bool(jac >= 0.5),
                        "per_scenario": per}
    met = all(checks[m][k] for m in checks for k in ("sign_pass", "spearman_pass", "jaccard_pass"))
    return {"rows": rows, "checks": checks, "exit_test_met": met}


def figures(sc_):
    OUT.mkdir(parents=True, exist_ok=True)
    colors = {"two_routes": "C0", "daganzo": "C1", "braess": "C2", "e1": "C3"}
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
    for i, mode in enumerate(("instant", "adapted")):
        for r in sc_["rows"]:
            if r["mode"] != mode or "sumo_dJ" not in r:
                continue
            ax[i].errorbar(r["sumo_dJ"], r["unsim_dJ"], xerr=2 * r["sumo_sd"], fmt="o" if r["significant"] else "x",
                           color=colors[r["scenario"]], ms=4, alpha=0.8, capsize=0, lw=0.6)
        lim = max(1.0, max(max(abs(r["sumo_dJ"]), abs(r["unsim_dJ"])) for r in sc_["rows"] if "sumo_dJ" in r)) * 1.2
        ax[i].plot([-lim, lim], [-lim, lim], "k:", lw=0.8)
        ax[i].axhline(0, color="k", lw=0.5)
        ax[i].axvline(0, color="k", lw=0.5)
        ax[i].set_xscale("symlog", linthresh=50)
        ax[i].set_yscale("symlog", linthresh=50)
        c = sc_["checks"][mode]
        ax[i].set(xlabel="SUMO ΔJ (veh-h, mean of 10 seeds; bars ±2 sd)", ylabel="UNsim ΔJ (veh-h)",
                  title=f"{mode}: sign {c['sign_accuracy']:.0%}, ρ {c['spearman']:.2f}, Jaccard {c['jaccard']:.2f}"
                        f"\n({c['n_significant']} significant of {c['n_levers']}; x = not significant)")
        for name, col in colors.items():
            ax[i].plot([], [], "o", color=col, label=name)
        ax[i].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_ripple_v1_agreement.png", dpi=130)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ts = test_set()
    raw = OUT / "ripple_v1_raw.json.gz"
    if "--score" not in sys.argv:
        print("unsim", flush=True)
        uns = run_unsim(ts)
        cal = json.load(open(e2.OUT / "e2_calibration.json"))
        WORK.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(e2.WORKERS) as pool:
            print("sumo", flush=True)
            sumo = run_sumo(pool, ts, cal)
        for runs in sumo.values():  # minutes stay in the gzip; routes are on disk
            for modes in runs.values():
                for rr in modes.values():
                    for r in rr:
                        r.pop("routes", None)
        with gzip.open(raw, "wt", encoding="utf-8") as f:
            json.dump({"unsim": uns, "sumo": sumo, "tau": cal["tau"]}, f,
                      default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o)))
    with gzip.open(raw, "rt", encoding="utf-8") as f:
        d = json.load(f)
    if "--score" in sys.argv and PARTIAL.exists():  # the partial file, when present, is the record of SUMO runs
        d["sumo"] = _grouped(_done())
        with gzip.open(raw, "wt", encoding="utf-8") as f:
            json.dump(d, f)
    sc_ = score(ts, d["unsim"], d["sumo"])
    for mode, c in sc_["checks"].items():
        print(f"{mode}: sign {c['sign_accuracy']:.2f} ({c['sign_pass']}), spearman {c['spearman']:.2f} "
              f"({c['spearman_pass']}), jaccard {c['jaccard']:.2f} ({c['jaccard_pass']}), "
              f"{c['n_significant']}/{c['n_levers']} significant")
        for name, p in c["per_scenario"].items():
            print(f"   {name}: {p}")
    print("EXIT TEST MET:", sc_["exit_test_met"])
    figures(sc_)
    with open(OUT / "ripple_v1.json", "w", newline="\n") as f:
        json.dump({"experiment": "Ripple map v1 vs SUMO perturbation", "sumo": version(), "seeds": SEEDS,
                   "unsim": d["unsim"], **sc_, "code_version": code_version()}, f, indent=1,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
