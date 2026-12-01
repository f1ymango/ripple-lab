"""E2b: give SUMO a capacity drop, then rerun E2's protocol.

Phase 1, benchmark. Candidates, qualification rules and the choice were
declared in docs/e2b-sumo-capacity-drop.md before any run; this script
follows them.

1. Screening (E2's lane-drop calibration roads only): for every candidate
   vehicle-type setting, sweep ``tau`` and interpolate the value giving
   1,800 veh/h/lane discharge on each road (seeds 0-2); confirm on seeds
   10-12 and apply the qualification rules.
2. Choice: the qualifying setting whose 3->2 implied drop is closest to 10%.
3. Rerun the ten E1 cases in SUMO with the chosen type at its 3->2 ``tau``;
   the other cases' SUMO runs and all UNsim runs are reused from E2
   (deterministic, engines unchanged). Score with E2's scorer.

Run from lab/ with SUMO installed (SUMO_HOME):
    python -m experiments.e2b_sumo_drop --screen   # screening only (EIDM runs are slow)
    python -m experiments.e2b_sumo_drop --group C --screen   # memory effect (TraCI), files *_c*
    python -m experiments.e2b_sumo_drop            # screening if not saved, then the E1 rerun
    python -m experiments.e2b_sumo_drop --score    # rescore saved runs
Reads results/e2/e2_raw.json.gz; writes results/e2b/ (screening kept in
e2b_screening.json.gz, so the rerun does not repeat it).
"""

from __future__ import annotations

import gzip
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments import e2_engine_agreement as e2
from ripple_lab.engine_sumo import Memory, SumoEngine, VehicleType, version
from ripple_lab.provenance import code_version

OUT = e2.LAB / "results" / "e2b"
WORK = e2.WORK.parent / "ripple_e2b"
STEP = 0.5
TAUS = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
SCREEN_SEEDS = [0, 1, 2]
CONFIRM_SEEDS = [10, 11, 12]
ROADS = ((2, 1, "2to1"), (3, 2, "3to2"))
TARGET = 1800.0
ONSET_RUN = 3  # minutes
SUFFIX = ""  # "_c" for the memory-effect group (set in main)
ACCEL_PROFILE = (("speedTable", "0 5 15 30"), ("maxAccelProfile", "1.0 1.5 2.6 2.6"))


T0S = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]  # candidate C: T0 sweep


def candidates(group: str = "AB") -> dict[str, dict]:
    """id -> {model, extra[, memory, taus]} as declared. Group "AB" is the
    first screening; "C" the memory effect (declared after it)."""
    out = {}
    if group == "C":
        for beta, tau_s in itertools.product((1.4, 1.8), (120, 300, 600)):
            out[f"C_b{beta}_t{tau_s}"] = {"model": "Krauss", "extra": (),
                                         "memory": {"beta": beta, "tau_s": float(tau_s)}, "taus": T0S}
        return out
    for tr, ta, mf in itertools.product((0.5, 1.0), (1.2, 3.0), (2, 5)):
        out[f"A_tr{tr}_ta{ta}_mf{mf}"] = {"model": "EIDM", "extra": (("treaction", tr), ("taccmax", ta),
                                                                     ("Mflatness", mf))}
    for asl, prof in itertools.product((1.0, 1.5, 2.0), (False, True)):
        extra = (("actionStepLength", asl),) + (ACCEL_PROFILE if prof else ())
        out[f"B_asl{asl}{'_prof' if prof else ''}"] = {"model": "Krauss", "extra": extra}
    return out


def vtype(cand: dict, tau: float) -> VehicleType:
    return VehicleType.for_jam(150, tau, model=cand["model"], extra=tuple(tuple(x) for x in cand["extra"]))


def memory(cand: dict) -> Memory | None:
    return Memory(**cand["memory"]) if cand.get("memory") else None


# ============================================================ lane-drop runs
def _road_job(job):
    cid, cand, up, down, tau, seed, workdir = job
    sc = e2.lane_drop(up, down, 1800.0)
    se = SumoEngine(sc, vtype(cand, tau), horizon_s=150 * 60, workdir=workdir, step_s=STEP, memory=memory(cand))
    r = se.run(seed)
    e = se.e
    last = e.pieces["U"][-1].name
    occ = r.occupancy[last]
    speed = np.where(occ > 0.1, r.outflow[last] * 60 / np.maximum(occ / 0.5, 1e-9), 100.0)
    queued = speed[:120] < 50
    # onset: first minute starting a run of ONSET_RUN queued minutes. A single
    # "queued" minute can be an artefact: a vehicle on the piece that has not
    # left it yet in that minute reads as speed 0 (found in the first
    # screening, seed 10 read onset at minute 1; see the write-up)
    run_ = np.convolve(queued.astype(int), np.ones(ONSET_RUN, int), "valid") == ONSET_RUN
    on = np.nonzero(run_)[0]
    onset = int(on[0]) if len(on) else None
    q = r.outflow[e.pieces["D"][-1].name] * 60
    pre = max((q[i:i + 5].mean() for i in range(0, (onset if onset is not None else 120) - 5)), default=float("nan"))
    window = list(range(onset + 5, 120)) if onset is not None else []
    stay = [m for m in window if queued[m]]
    dis = float(q[stay].mean()) if len(stay) > 10 else float("nan")
    return {"cand": cid, "up": up, "down": down, "tau": tau, "seed": seed, "onset_min": onset,
            "pre_breakdown_per_lane": pre / down, "discharge_per_lane": dis / down,
            "implied_drop": 1 - dis / pre if np.isfinite(dis) and pre > 0 else float("nan"),
            "queued_share": len(stay) / len(window) if window else 0.0,
            "collisions": r.metrics["collisions"], "teleports": r.metrics["teleports"], "seconds": r.seconds,
            "discharge_series": q.tolist(), "queued": queued.astype(int).tolist()}


def screen(pool, group: str = "AB") -> dict:
    cands = candidates(group)
    jobs = [(cid, c, up, down, tau, s, str(WORK / f"scr_{cid}_{up}{down}_{tau}_{s}"))
            for cid, c in cands.items() for up, down, _ in ROADS for tau in c.get("taus", TAUS) for s in SCREEN_SEEDS]
    rows = list(pool.map(_road_job, jobs, chunksize=2))
    fit = {}
    for cid in cands:
        fit[cid] = {}
        taus = cands[cid].get("taus", TAUS)
        for up, down, key in ROADS:
            dis = np.array([np.nanmean([r["discharge_per_lane"] for r in rows
                                        if r["cand"] == cid and r["up"] == up and r["tau"] == t] or [np.nan])
                            for t in taus])
            ok = np.isfinite(dis)
            tau = None
            if ok.sum() >= 2 and dis[ok].min() <= TARGET <= dis[ok].max():
                order = np.argsort(dis[ok])
                tau = round(float(np.interp(TARGET, dis[ok][order], np.array(taus)[ok][order])), 3)
            fit[cid][key] = {"tau": tau, "discharge_by_tau": dict(zip(map(str, taus), map(float, dis)))}
    return {"rows": [{k: v for k, v in r.items() if k not in ("discharge_series", "queued")} for r in rows],
            "fit": fit, "candidates": {k: {kk: (list(vv) if kk == "extra" else vv) for kk, vv in v.items()}
                                       for k, v in cands.items()},
            **confirm(pool, fit, group)}


def confirm(pool, fit, group: str = "AB") -> dict:
    """Confirmation runs at the fitted taus and the declared rules."""
    cands = candidates(group)
    jobs = [(cid, cands[cid], up, down, fit[cid][key]["tau"], s, str(WORK / f"chk_{cid}_{up}{down}_{s}"))
            for cid in cands for up, down, key in ROADS if fit[cid][key]["tau"] is not None for s in CONFIRM_SEEDS]
    conf = list(pool.map(_road_job, jobs, chunksize=1))
    result = {}
    for cid in cands:
        per = {}
        for up, down, key in ROADS:
            rr = [r for r in conf if r["cand"] == cid and r["up"] == up]
            if not rr:
                per[key] = {"tau": None, "rules": {"discharge": False, "drop": False, "persists": False, "safe": False}}
                continue
            dis = float(np.nanmean([r["discharge_per_lane"] for r in rr]))
            pre = float(np.nanmean([r["pre_breakdown_per_lane"] for r in rr]))
            drop = 1 - dis / pre
            share = float(np.mean([r["queued_share"] for r in rr]))
            unsafe = sum(r["collisions"] + r["teleports"] for r in rr)
            per[key] = {"tau": fit[cid][key]["tau"], "discharge_per_lane": dis, "pre_breakdown_per_lane": pre,
                        "implied_drop": drop, "queued_share": share, "collisions_teleports": unsafe,
                        "drop_by_seed": [r["implied_drop"] for r in rr],
                        "rules": {"discharge": bool(abs(dis / TARGET - 1) <= 0.05),
                                  "drop": bool(0.05 <= drop <= 0.20),
                                  "persists": bool(all(r["queued_share"] >= 0.8 for r in rr)),
                                  "safe": unsafe == 0}}
        qualifies = all(all(per[k]["rules"].values()) for _, _, k in ROADS)
        result[cid] = {"roads": per, "qualifies": qualifies}
    q = [cid for cid in cands if result[cid]["qualifies"]]
    chosen = min(q, key=lambda c: abs(result[c]["roads"]["3to2"]["implied_drop"] - 0.10)) if q else None
    return {"confirm": conf, "result": result, "chosen": chosen}


# ============================================================ E1 rerun
def _e1_job(job):
    name, sc, cand, tau, seed, kind, workdir = job
    se = SumoEngine(sc, vtype(cand, tau), workdir=workdir, step_s=STEP, memory=memory(cand))
    kw = {}
    if kind == "alinea":
        from experiments.e1_metering import make_alinea
        from ripple_lab import scenario as spec
        from ripple_lab.engine_unsim import CorridorBridge
        kw["controller"] = CorridorBridge(se.e, spec.to_corridor(sc)).controller(make_alinea())
    elif isinstance(kind, (int, float)):
        kw["meter_rates"] = {lv: float(kind) for lv in se.e.meters}
    r = se.run(seed, **kw)
    last = {}
    for l in sc["link"]:
        pc = se.e.pieces[l["link_id"]][-1]
        last[l["link_id"]] = (r.occupancy[pc.name] / pc.length_km / pc.lanes).tolist()
    ser = {k: {kk: np.asarray(vv).tolist() for kk, vv in v.items()} for k, v in e2.sumo_series(r).items()}
    return {"case": name, "seed": seed, "metrics": r.metrics, "series": ser, "last_density": last,
            "released": dict(r.released), "seconds": r.seconds}


def rerun_e1(pool, scr, e2_mat, group: str = "AB") -> dict:
    cand = candidates(group)[scr["chosen"]]
    tau = scr["fit"][scr["chosen"]]["3to2"]["tau"]
    jobs, meta = [], dict(e2_mat["meta"])
    for name, (f, var, edit, fam, setting, kind, drop) in e2.cases().items():
        if drop != "ltm":
            continue
        sc = e2.load(f, var, edit)
        meta[name] = {"family": fam, "setting": setting, "tau": tau, "vtype": scr["chosen"]}
        for s in e2.SEEDS:
            jobs.append((name, sc, cand, tau, s, kind, str(WORK / f"e1_{name}_{s}")))
    sumo = {k: v for k, v in e2_mat["sumo"].items() if not k.startswith("e1_")}
    new = {}
    for r in pool.map(_e1_job, jobs):
        new.setdefault(r["case"], []).append(r)
        print(f"  sumo {r['case']} seed {r['seed']}: TTS {r['metrics']['total_time_spent_veh_h']:.1f} "
              f"collisions {r['metrics']['collisions']} ({r['seconds']:.0f} s)", flush=True)
    order = list(e2.cases())
    sumo.update(new)
    return {"meta": meta, "sumo": {k: sumo[k] for k in order}}


# ============================================================ figures
def screening_figure(scr):
    OUT.mkdir(parents=True, exist_ok=True)
    res = scr["result"]
    # screening: implied drop vs discharge, per candidate, both roads
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axhspan(0.05, 0.20, color="C2", alpha=0.08, label="declared drop range 5-20%")
    ax.axvspan(TARGET * 0.95, TARGET * 1.05, color="C0", alpha=0.08, label="discharge 1,800 ±5%")
    for cid, r in res.items():
        for key, mk in (("2to1", "o"), ("3to2", "s")):
            x = r["roads"][key]
            if x.get("tau") is None:
                continue
            col = "C2" if r["qualifies"] else ("C1" if cid.startswith("A") else "C3")
            ax.plot(x["discharge_per_lane"], x["implied_drop"], mk, color=col, alpha=0.8)
            if key == "3to2":
                ax.annotate(cid, (x["discharge_per_lane"], x["implied_drop"]), fontsize=6, xytext=(3, 2),
                            textcoords="offset points")
    ax.plot([], [], "o", color="k", label="2→1 road")
    ax.plot([], [], "s", color="k", label="3→2 road")
    ax.axhline(0.10, color="k", ls=":", lw=1, label="UNsim E1 drop 10%")
    ax.set(xlabel="queue discharge at fitted tau (veh/h/lane)", ylabel="implied capacity drop",
           title="E2b screening (confirmation seeds)\ngreen: qualifies; orange: EIDM; red: Krauss")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / f"fig_e2b{SUFFIX}_screening.png", dpi=130)
    plt.close(fig)

    # implied drop per road, every candidate with a fitted tau
    fig, ax = plt.subplots(figsize=(10, 4.2))
    names = [c for c in res if any(res[c]["roads"][k].get("tau") for k in ("2to1", "3to2"))]
    x = np.arange(len(names))
    for j, (key, col) in enumerate((("2to1", "C1"), ("3to2", "C0"))):
        for i, c in enumerate(names):
            r = res[c]["roads"][key]
            if r.get("tau") is None:
                ax.text(i + (j - 0.5) * 0.36, 0.005, "no tau\nreaches\n1,800", ha="center", fontsize=6, color=col)
                continue
            ax.bar(i + (j - 0.5) * 0.36, r["implied_drop"], 0.36, color=col, label=f"{key[0]}→{key[-1]} lanes" if i == 0 else None)
            ax.plot([i + (j - 0.5) * 0.36] * len(r["drop_by_seed"]), r["drop_by_seed"], "k.", ms=3)
    ax.axhspan(0.05, 0.20, color="C2", alpha=0.08, label="declared range 5-20%")
    ax.axhline(0.10, color="k", ls=":", lw=1, label="UNsim E1 drop 10%")
    ax.set_xticks(x, names, rotation=30, ha="right", fontsize=7)
    ax.set(ylabel="implied capacity drop (dots: seeds)", title="E2b: SUMO capacity drop at the fitted tau, both lane-drop roads")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(OUT / f"fig_e2b{SUFFIX}_drop_by_road.png", dpi=130)
    plt.close(fig)


def figures(scr, sc_new, sc_old, mat, uns):
    screening_figure(scr)
    # discharge over time on the 3->2 road: default Krauss (E2) vs chosen
    if scr["chosen"]:
        rr = [r for r in scr["confirm"] if r["cand"] == scr["chosen"] and r["up"] == 3]
        fig, ax = plt.subplots(figsize=(8, 4))
        for r in rr:
            ax.plot(np.asarray(r["discharge_series"]) / 2, lw=0.8, alpha=0.7)
        ax.axhline(TARGET, color="k", ls="--", lw=1)
        ax.set(xlabel="minute", ylabel="flow past the lane drop (veh/h/lane)",
               title=f"3→2 lane drop, chosen type {scr['chosen']} (3 seeds)")
        fig.tight_layout()
        fig.savefig(OUT / f"fig_e2b{SUFFIX}_lane_drop.png", dpi=130)
        plt.close(fig)

    # lever effects, E2 vs E2b, E1 only
    def eff(sc):
        return {x["effect"]: x for x in next(c for c in sc["checks"]
                                             if c["test"] == "sign of every significant lever effect")["detail"]
                if x["effect"].startswith("e1")}
    old, new = eff(sc_old), eff(sc_new)
    names = list(new)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    y = np.arange(len(names))
    ax.barh(y + 0.27, [new[k]["unsim"] for k in names], 0.27, color="C0", label="UNsim (10% drop)")
    ax.barh(y, [new[k]["sumo_mean"] for k in names], 0.27, xerr=[2 * new[k]["sumo_sd"] for k in names],
            color="C2", label=f"SUMO with drop ({scr['chosen']})", capsize=2)
    ax.barh(y - 0.27, [old[k]["sumo_mean"] for k in names], 0.27, xerr=[2 * old[k]["sumo_sd"] for k in names],
            color="C7", label="SUMO default (E2)", capsize=2)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_yticks(y, names, fontsize=7)
    ax.set(xlabel="ΔTTS against no metering (veh-h; bars ±2 sd)", title="E1 lever effects: E2 vs E2b")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / f"fig_e2b{SUFFIX}_effects.png", dpi=130)
    plt.close(fig)

    # E1 normal: vehicles on M7 over time
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for i, case in enumerate(("e1_normal_none", "e1_normal_alinea")):
        for r in mat["sumo"][case]:
            ax[i].plot(r["series"]["M7"]["veh"], color="C2", lw=0.5, alpha=0.5)
        ax[i].plot(uns[f"{case}|multipoint"]["series"]["M7"]["veh"], color="C0", lw=1.5, label="UNsim")
        ax[i].plot([], [], color="C2", label="SUMO with drop, seeds")
        ax[i].set(title=f"{case}: vehicles on M7", xlabel="minute", ylabel="vehicles")
        ax[i].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / f"fig_e2b{SUFFIX}_series.png", dpi=130)
    plt.close(fig)


def _dump(obj, path, **kw):
    with open(path, "w", newline="\n") as f:
        json.dump(obj, f, default=lambda o: o.item() if hasattr(o, "item") else str(o), **kw)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(e2.OUT / "e2_raw.json.gz", "rt", encoding="utf-8") as f:
        d = json.load(f)
    e2_mat, uns = d["matrix"], d["unsim"]
    global SUFFIX
    group = sys.argv[sys.argv.index("--group") + 1] if "--group" in sys.argv else "AB"
    SUFFIX = "_c" if group == "C" else ""
    scr_file, raw = OUT / f"e2b{SUFFIX}_screening.json.gz", OUT / f"e2b{SUFFIX}_raw.json.gz"
    if "--score" not in sys.argv:
        WORK.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(e2.WORKERS) as pool:
            if not scr_file.exists():
                print("screening", flush=True)
                scr = screen(pool, group)
                with gzip.open(scr_file, "wt", encoding="utf-8") as f:
                    json.dump(scr, f, default=lambda o: o.item() if hasattr(o, "item") else str(o))
            with gzip.open(scr_file, "rt", encoding="utf-8") as f:
                scr = json.load(f)
            if "--reconfirm" in sys.argv:  # confirmation again with the current measure; fits kept
                print("confirmation", flush=True)
                scr.update(confirm(pool, scr["fit"], group))
                with gzip.open(scr_file, "wt", encoding="utf-8") as f:
                    json.dump(scr, f, default=lambda o: o.item() if hasattr(o, "item") else str(o))
            for cid, r in scr["result"].items():
                print(cid, {k: (v.get("tau"), round(v.get("discharge_per_lane", float("nan")), 1),
                                round(v.get("implied_drop", float("nan")), 3), v["rules"])
                            for k, v in r["roads"].items()}, "QUALIFIES" if r["qualifies"] else "", flush=True)
            print("chosen:", scr["chosen"], flush=True)
            if "--screen" in sys.argv:
                screening_figure(scr)
                _dump({"experiment": "E2b SUMO capacity drop: screening", "sumo": version(), "step_s": STEP,
                       "fit": scr["fit"], "result": scr["result"], "chosen": scr["chosen"],
                       "candidates": scr["candidates"], "code_version": code_version()},
                      OUT / f"e2b{SUFFIX}_screening.json", indent=2)
                return
            mat = None
            if scr["chosen"]:
                print("E1 rerun (SUMO with drop)", flush=True)
                mat = rerun_e1(pool, scr, e2_mat, group)
        with gzip.open(raw, "wt", encoding="utf-8") as f:
            json.dump({"matrix": mat}, f, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    with gzip.open(scr_file, "rt", encoding="utf-8") as f:
        scr = json.load(f)
    with gzip.open(raw, "rt", encoding="utf-8") as f:
        mat = json.load(f)["matrix"]
    summary = {"experiment": "E2b SUMO capacity drop, E2 rerun", "sumo": version(), "step_s": STEP,
               "screening": {"fit": scr["fit"], "result": scr["result"], "chosen": scr["chosen"],
                             "candidates": scr["candidates"]}, "code_version": code_version()}
    if mat is None:
        print("no candidate qualified; no rerun")
    else:
        sc_old = e2.score(None, e2_mat, uns)
        sc_new = e2.score(None, mat, uns)
        for c in sc_new["checks"]:
            v = c["value"]
            v = f"{v:.3g}" if isinstance(v, float) else v
            print(f"{'PASS' if c['pass'] else 'MISS'} [{c['kind']}] {c['test']}: {v}")
        print("VERDICT:", sc_new["verdict"])
        figures(scr, sc_new, sc_old, mat, uns)
        summary.update({**sc_new, "e2_verdict": sc_old["verdict"]})
    _dump(summary, OUT / f"e2b{SUFFIX}_sumo_drop.json", indent=2)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
