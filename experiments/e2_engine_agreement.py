"""E2: does UNsim agree with SUMO enough to search with?

Phase 1, benchmark. Protocol, measures and tolerances were declared in
docs/e2-engine-agreement.md before calibration and before any test run; this
script follows them.

1. Calibration (own networks): SUMO's queue discharge at a lane drop (2->1
   and 3->2 lanes) against Krauss ``tau``; ``tau`` chosen so the discharge per
   lane equals UNsim's, capacity x (1 - drop).
2. Test matrix: E1 corridor (normal, incident; 5 meter settings), two routes
   (1 or 2 lanes at the bottleneck), dynamic Braess (bridge closed or open),
   Daganzo spillback. SUMO 10 seeds per case; UNsim one run.
3. Scoring against the declared tolerances.

Run from lab/ with SUMO installed (SUMO_HOME):
    python -m experiments.e2_engine_agreement            # about 40 minutes, 12 processes
    python -m experiments.e2_engine_agreement --score    # rescore saved runs
Writes results/e2/.
"""

from __future__ import annotations

import copy
import gzip
import json
import math
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from ripple_lab import scenario as spec
from ripple_lab.engine_sumo import SumoEngine, VehicleType, version
from ripple_lab.engine_unsim import RAMPS, CorridorBridge, Engine
from ripple_lab.provenance import code_version

LAB = Path(__file__).resolve().parents[1]
SCEN = LAB / "scenarios"
OUT = LAB / "results" / "e2"
SEEDS = list(range(10))
WORKERS = 12
TAUS = [1.0, 1.2, 1.4, 1.6, 1.8]
CAL_SEEDS = [0, 1, 2]
WORK = Path(tempfile.gettempdir()) / "ripple_e2"


# ============================================================ scenarios
def lane_drop(up: int, down: int, cap: float) -> dict:
    """Calibration network: 4 km at ``up`` lanes, then 2 km at ``down``;
    demand rising to 1.7 x the downstream capacity so a queue forms."""
    u = dict(spec.UNITS)
    peak = 1.7 * cap * down
    return spec.from_dict({
        "ripple_scenario": "0.1", "name": f"lane drop {up}->{down}", "config": u,
        "node": [{"node_id": n, "x_coord": x, "y_coord": 0} for n, x in (("O", 0), ("LD", 4), ("E", 6))],
        "link": [{"link_id": "U", "from_node_id": "O", "to_node_id": "LD", "directed": True, "facility_type": "freeway",
                  "length": 4.0, "lanes": up, "free_speed": 100, "capacity": cap, "rpl_jam_density": 150},
                 {"link_id": "D", "from_node_id": "LD", "to_node_id": "E", "directed": True, "facility_type": "freeway",
                  "length": 2.0, "lanes": down, "free_speed": 100, "capacity": cap, "rpl_jam_density": 150}],
        "demand": [{"origin_node_id": "O", "destination_node_id": "E",
                    "profile": {"minutes": [0, 60, 120], "veh_h": [0.5 * cap * down, peak, peak]}}],
        "behaviour": {"model": "fixed_splits"}, "physics": {"cell_length": 0.5}})


def load(name, variant=None, edit=None):
    sc = copy.deepcopy(spec.load(SCEN / name, variant))
    if edit:
        edit(sc)
    spec.validate(sc)
    return sc


def _set_link(link_id, **kw):
    def edit(sc):
        for l in sc["link"]:
            if l["link_id"] == link_id:
                l.update(kw)
    return edit


def _both(*edits):
    def edit(sc):
        for f in edits:
            f(sc)
    return edit


SB_LONGER = _set_link("S-B", length=6.1)  # no exact route ties (R2 finding 4)
METER_RATES = (600, 450, 300)


def cases():
    """name -> (scenario file, variant, edit, family, setting, controller kind, UNsim drop)."""
    out = {}
    for v in ("normal", "incident"):
        var = None if v == "normal" else "incident"
        out[f"e1_{v}_none"] = ("e1_corridor.json", var, None, f"e1_{v}", "none", None, "ltm")
        out[f"e1_{v}_alinea"] = ("e1_corridor.json", var, None, f"e1_{v}", "alinea", "alinea", "ltm")
        for r in METER_RATES:
            out[f"e1_{v}_meter{r}"] = ("e1_corridor.json", var, None, f"e1_{v}", f"meter {r}", r, "ltm")
    out["two_routes_1lane"] = ("two_routes.json", "multipoint", None, "two_routes", "b1 1 lane", None, None)
    out["two_routes_2lanes"] = ("two_routes.json", "multipoint", _set_link("b1", lanes=2), "two_routes",
                                "b1 2 lanes", None, None)
    out["braess_closed"] = ("braess_dynamic.json", "multipoint", SB_LONGER, "braess", "bridge closed", None, None)
    out["braess_open"] = ("braess_dynamic.json", "bridge_multipoint", SB_LONGER, "braess", "bridge open", None, None)
    out["daganzo"] = ("daganzo_spillback.json", "multipoint", None, "daganzo", "as is", None, None)
    return out


BASELINE = {"e1_normal": "none", "e1_incident": "none", "two_routes": "b1 1 lane", "braess": "bridge closed"}
BOTTLENECK = {"e1": [("M8", "M7")], "two_routes": [("b1", "a1")], "braess": [("A1-A", "S-A1"), ("B1-E", "B-B1")],
              "daganzo": [("b1", "a1")]}


def tau_for(family_file: str, cal: dict) -> float:
    return cal["tau"]["3to2"] if family_file == "e1_corridor.json" else cal["tau"]["2to1"]


# ============================================================ per-minute series
def unsim_series(run) -> dict:
    """Per scenario link: inflow and outflow (veh per minute) and vehicles on it
    (mean per minute), from a UNsim Run."""
    e = run.engine
    n = int(round(60 / e.dt))
    m = e.tsize // n
    out = {}
    for l in e.sc["link"]:
        pcs = e.pieces[l["link_id"]]
        i0, i1 = e.index[pcs[0].name], e.index[pcs[-1].name]
        occ = sum(run.occupancy[e.index[p.name]] for p in pcs)
        out[l["link_id"]] = {"in": np.diff(run.arr[i0, ::n])[:m], "out": np.diff(run.dep[i1, ::n])[:m],
                             "veh": occ[: m * n].reshape(m, n).mean(axis=1)}
    return out


def sumo_series(run) -> dict:
    e = run.engine.e
    out = {}
    for l in e.sc["link"]:
        pcs = e.pieces[l["link_id"]]
        out[l["link_id"]] = {"in": run.inflow[pcs[0].name], "out": run.outflow[pcs[-1].name],
                             "veh": sum(run.occupancy[p.name] for p in pcs)}
    return out


# ============================================================ workers
def _sumo_job(job):
    name, sc, tau, seed, kind, workdir = job
    se = SumoEngine(sc, VehicleType.for_jam(150, tau), workdir=workdir)
    kw = {}
    if kind == "alinea":
        from experiments.e1_metering import make_alinea
        kw["controller"] = CorridorBridge(se.e, spec.to_corridor(sc)).controller(make_alinea())
    elif isinstance(kind, (int, float)):
        kw["meter_rates"] = {lv: float(kind) for lv in se.e.meters}
    r = se.run(seed, **kw)
    last = {}
    for l in sc["link"]:
        pc = se.e.pieces[l["link_id"]][-1]
        last[l["link_id"]] = (r.occupancy[pc.name] / pc.length_km / pc.lanes).tolist()
    ser = {k: {kk: np.asarray(vv).tolist() for kk, vv in v.items()} for k, v in sumo_series(r).items()}
    released = {lv: n for lv, n in r.released.items()}
    return {"case": name, "seed": seed, "metrics": r.metrics, "series": ser, "last_density": last,
            "released": released, "seconds": r.seconds}


def _cal_job(job):
    up, down, cap, tau, seed, workdir = job
    sc = lane_drop(up, down, cap)
    se = SumoEngine(sc, VehicleType.for_jam(150, tau), horizon_s=150 * 60, workdir=workdir)
    r = se.run(seed)
    e = se.e
    last = e.pieces["U"][-1].name
    occ = r.occupancy[last]
    qin = r.outflow[last] * 60
    speed = np.where(occ > 0.1, qin / np.maximum(occ / 0.5, 1e-9), 100.0)
    queued = speed[:120] < 50
    on = np.nonzero(queued)[0]
    onset = int(on[0]) if len(on) else None
    q = r.outflow[e.pieces["D"][-1].name] * 60
    pre = max((q[i:i + 5].mean() for i in range(0, (onset if onset is not None else 120) - 5)), default=float("nan"))
    stay = [m for m in range(120) if queued[m] and onset is not None and m >= onset + 5]
    dis = float(q[stay].mean()) if len(stay) > 10 else float("nan")
    dens = [r.occupancy[p.name][m] / 0.5 / up for p in e.pieces["U"] for m in stay
            if r.outflow[p.name][m] * 60 / max(r.occupancy[p.name][m] / 0.5, 1e-9) < 50]
    return {"up": up, "down": down, "tau": tau, "seed": seed, "onset_min": onset, "pre_breakdown_per_lane": pre / down,
            "discharge_per_lane": dis / down, "queue_density_per_lane": float(np.mean(dens)) if dens else float("nan"),
            "queued_minutes": len(stay)}


# ============================================================ stages
def calibrate(pool) -> dict:
    jobs = [(up, down, 1800.0, tau, s, str(WORK / f"cal_{up}{down}_{tau}_{s}"))
            for up, down in ((2, 1), (3, 2)) for tau in TAUS for s in CAL_SEEDS]
    rows = list(pool.map(_cal_job, jobs))
    out = {"rows": rows, "tau": {}, "at_tau": {}}
    for up, down, key in ((2, 1, "2to1"), (3, 2, "3to2")):
        dis = [np.nanmean([r["discharge_per_lane"] for r in rows if r["up"] == up and r["tau"] == t]) for t in TAUS]
        # discharge falls with tau: interpolate the tau giving 1,800 veh/h/lane
        order = np.argsort(dis)
        tau = float(np.interp(1800.0, np.array(dis)[order], np.array(TAUS)[order]))
        out["tau"][key] = round(tau, 3)
        out[f"discharge_by_tau_{key}"] = dict(zip(map(str, TAUS), map(float, dis)))
    # check at the chosen taus
    check = [(up, down, 1800.0, out["tau"][key], s, str(WORK / f"calchk_{up}{down}_{s}"))
             for up, down, key in ((2, 1, "2to1"), (3, 2, "3to2")) for s in (10, 11, 12)]
    rows2 = list(pool.map(_cal_job, check))
    for up, down, key in ((2, 1, "2to1"), (3, 2, "3to2")):
        rr = [r for r in rows2 if r["up"] == up]
        pre = np.nanmean([r["pre_breakdown_per_lane"] for r in rr])
        dis = np.nanmean([r["discharge_per_lane"] for r in rr])
        kq = np.nanmean([r["queue_density_per_lane"] for r in rr])
        out["at_tau"][key] = {"tau": out["tau"][key], "discharge_per_lane": dis, "pre_breakdown_per_lane": pre,
                              "implied_drop": 1 - dis / pre, "queue_density_per_lane": kq,
                              "wave_speed_kmh": dis / (150 - kq), "rows": rr}
    out["unsim_wave_speed_kmh"] = {"capacity 1800": 1800 / (150 - 18), "capacity 2000": 2000 / (150 - 20)}
    return out


def run_matrix(pool, cal) -> dict:
    jobs, meta = [], {}
    for name, (f, var, edit, fam, setting, kind, drop) in cases().items():
        sc = load(f, var, edit)
        tau = tau_for(f, cal)
        meta[name] = {"family": fam, "setting": setting, "tau": tau}
        for s in SEEDS:
            jobs.append((name, sc, tau, s, kind, str(WORK / f"case_{name}_{s}")))
    res = {}
    for r in pool.map(_sumo_job, jobs):
        res.setdefault(r["case"], []).append(r)
        print(f"  sumo {r['case']} seed {r['seed']}: TTS {r['metrics']['total_time_spent_veh_h']:.1f} "
              f"({r['seconds']:.0f} s)", flush=True)
    return {"meta": meta, "sumo": res}


def run_unsim() -> dict:
    out = {}
    for name, (f, var, edit, fam, setting, kind, drop) in cases().items():
        for est in ("multipoint", "average_density"):
            if est == "average_density" and drop == "ltm":
                continue  # E1 has no route choice
            v = var
            if est == "average_density" and var:
                v = {"multipoint": None, "bridge_multipoint": "bridge"}.get(var, var)
            sc = load(f, v, edit)
            e = Engine(sc)
            kw = {}
            if kind == "alinea":
                from experiments.e1_metering import make_alinea
                kw["controller"] = CorridorBridge(e, spec.to_corridor(sc)).controller(make_alinea())
            elif isinstance(kind, (int, float)):
                kw["controller"] = lambda obs, r=float(kind), lv=list(e.meters): {x: r for x in lv}
            r = e.run(drop=drop, **kw)
            last = {}
            for l in sc["link"]:
                pc = e.pieces[l["link_id"]][-1]
                ser = r.occupancy[e.index[pc.name]]
                n = int(round(60 / e.dt))
                m = e.tsize // n
                last[l["link_id"]] = (ser[: m * n].reshape(m, n).mean(axis=1) / pc.length_km / pc.lanes).tolist()
            out[f"{name}|{est}"] = {"metrics": r.metrics,
                                    "series": {k: {kk: np.asarray(vv).tolist() for kk, vv in v_.items()}
                                               for k, v_ in unsim_series(r).items()},
                                    "last_density": last}
        print(f"  unsim {name} done", flush=True)
    return out


# ============================================================ scoring
def _critical(sc, link_id):
    l = next(x for x in sc["link"] if x["link_id"] == link_id)
    return float(l["capacity"]) / float(l["free_speed"])


def _onset(density, kc):
    on = np.nonzero(np.asarray(density) > kc)[0]
    return int(on[0]) if len(on) else None


def _discharge(series_out, density, kc):
    d = np.asarray(density)
    q = np.asarray(series_out)[: len(d)]
    mask = d > kc
    return float(q[mask].mean() * 60) if mask.sum() >= 5 else None


def geh(m, c):
    return math.sqrt(2 * (m - c) ** 2 / (m + c)) if m + c > 0 else 0.0


def score(cal, mat, uns) -> dict:
    checks, table = [], {}
    meta, sumo = mat["meta"], mat["sumo"]
    tts_s = {k: np.array([r["metrics"]["total_time_spent_veh_h"] for r in sorted(v, key=lambda r: r["seed"])])
             for k, v in sumo.items()}
    tts_u = {k: uns[f"{k}|multipoint"]["metrics"]["total_time_spent_veh_h"] for k in sumo}
    tts_u_avg = {k: uns[f"{k}|average_density"]["metrics"]["total_time_spent_veh_h"]
                 for k in sumo if f"{k}|average_density" in uns}

    # ---------------- primary: ranking (E1)
    for fam in ("e1_normal", "e1_incident"):
        names = [k for k in sumo if meta[k]["family"] == fam]
        rho = spearmanr([tts_u[k] for k in names], [tts_s[k].mean() for k in names]).statistic
        checks.append({"kind": "primary", "test": f"{fam}: ranking of 5 meter settings (Spearman)", "value": float(rho),
                       "pass": bool(rho >= 0.8), "detail": {k: [tts_u[k], float(tts_s[k].mean())] for k in names}})
    # ---------------- primary: signs
    effects = []
    for fam, base in BASELINE.items():
        b = next(k for k in sumo if meta[k]["family"] == fam and meta[k]["setting"] == base)
        for k in sumo:
            if meta[k]["family"] != fam or k == b:
                continue
            d = tts_s[k] - tts_s[b]
            du = tts_u[k] - tts_u[b]
            sig = abs(d.mean()) > 2 * d.std(ddof=1)
            effects.append({"effect": f"{fam}: {meta[k]['setting']} vs {base}", "sumo_mean": float(d.mean()),
                            "sumo_sd": float(d.std(ddof=1)), "unsim": float(du), "significant": bool(sig),
                            "same_sign": bool(np.sign(du) == np.sign(d.mean()))})
    sig = [x for x in effects if x["significant"]]
    checks.append({"kind": "primary", "test": "sign of every significant lever effect",
                   "value": f"{sum(x['same_sign'] for x in sig)} of {len(sig)}",
                   "pass": all(x["same_sign"] for x in sig), "detail": effects})
    br = next(x for x in effects if x["effect"].startswith("braess"))
    checks.append({"kind": "primary", "test": "Braess paradox sign (bridge open minus closed)",
                   "value": f"SUMO {br['sumo_mean']:+.1f} veh-h, UNsim {br['unsim']:+.1f}",
                   "pass": bool(br["same_sign"] and br["sumo_mean"] > 0 and br["unsim"] > 0)})

    # ---------------- secondary
    for k in sumo:
        sc_ = load(*cases()[k][:3])
        rel = tts_u[k] / tts_s[k].mean() - 1
        table[k] = {"family": meta[k]["family"], "setting": meta[k]["setting"], "tau": meta[k]["tau"],
                    "sumo_tts_mean": float(tts_s[k].mean()), "sumo_tts_sd": float(tts_s[k].std(ddof=1)),
                    "unsim_tts": tts_u[k], "unsim_tts_average_density": tts_u_avg.get(k), "relative": float(rel),
                    "sumo_waiting_veh_h": float(np.mean([r["metrics"]["waiting_to_enter_veh_h"] for r in sumo[k]])),
                    "sumo_unfinished": float(np.mean([r["metrics"]["vehicles_left_at_horizon"] for r in sumo[k]])),
                    "sumo_teleports": int(sum(r["metrics"]["teleports"] for r in sumo[k])),
                    "sumo_seconds": float(np.mean([r["seconds"] for r in sumo[k]]))}
        checks.append({"kind": "secondary", "test": f"TTS {k}", "value": float(rel), "pass": bool(abs(rel) <= 0.15)})
        fam_key = meta[k]["family"].split("_")[0] if meta[k]["family"].startswith("e1") else meta[k]["family"]
        for bott, up in BOTTLENECK[fam_key]:
            kc = _critical(sc_, up)
            u = uns[f"{k}|multipoint"]
            dis_u = _discharge(u["series"][bott]["out"], u["last_density"][up], kc)
            on_u = _onset(u["last_density"][up], kc)
            dis_s = [_discharge(r["series"][bott]["out"], r["last_density"][up], kc) for r in sumo[k]]
            on_s = [_onset(r["last_density"][up], kc) for r in sumo[k]]
            dis_s = [x for x in dis_s if x is not None]
            on_s = [x for x in on_s if x is not None]
            entry = {"bottleneck": bott, "unsim_discharge": dis_u, "sumo_discharge": float(np.mean(dis_s)) if dis_s else None,
                     "unsim_onset_min": on_u, "sumo_onset_min": float(np.mean(on_s)) if on_s else None,
                     "sumo_seeds_queued": len(on_s)}
            table[k].setdefault("bottlenecks", []).append(entry)
            if dis_u is not None and dis_s:
                rel_d = dis_u / np.mean(dis_s) - 1
                checks.append({"kind": "secondary", "test": f"discharge {k} {bott}", "value": float(rel_d),
                               "pass": bool(abs(rel_d) <= 0.05)})
            elif (dis_u is None) != (not dis_s):
                checks.append({"kind": "secondary", "test": f"discharge {k} {bott}",
                               "value": f"queued in {'UNsim' if dis_u is not None else 'SUMO'} only", "pass": False})
            if on_u is not None and on_s:
                d_on = on_u - np.mean(on_s)
                checks.append({"kind": "secondary", "test": f"queue onset {k} {bott}", "value": float(d_on),
                               "pass": bool(abs(d_on) <= 5)})
            elif (on_u is None) != (not on_s):
                checks.append({"kind": "secondary", "test": f"queue onset {k} {bott}",
                               "value": f"queue in {'UNsim' if on_u is not None else 'SUMO'} only", "pass": False})
    # GEH per scenario family
    for fam in sorted({m["family"] for m in meta.values()}):
        vals = []
        for k in [x for x in sumo if meta[x]["family"] == fam]:
            sc_ = load(*cases()[k][:3])
            u = uns[f"{k}|multipoint"]["series"]
            for l in sc_["link"]:
                if l.get("facility_type") in RAMPS:
                    continue
                lid = l["link_id"]
                mu = np.asarray(u[lid]["in"])
                cs = np.mean([np.asarray(r["series"][lid]["in"])[: len(mu)] for r in sumo[k]], axis=0)
                n = min(len(mu), len(cs)) // 15
                for b in range(n):
                    m_, c_ = 4 * mu[15 * b:15 * (b + 1)].sum(), 4 * cs[15 * b:15 * (b + 1)].sum()
                    if m_ + c_ > 0:
                        vals.append(geh(m_, c_))
        share = float(np.mean(np.array(vals) < 5)) if vals else float("nan")
        checks.append({"kind": "secondary", "test": f"GEH < 5 share, {fam}", "value": share,
                       "pass": bool(share >= 0.85), "n_bins": len(vals)})
    primary_ok = all(c["pass"] for c in checks if c["kind"] == "primary")
    return {"checks": checks, "cases": table,
            "verdict": "fit for search" if primary_ok else "screening only; SUMO in the loop"}


# ============================================================ figures
def figures(cal, mat, uns, sc_):
    OUT.mkdir(parents=True, exist_ok=True)
    # calibration
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for key, (up, down) in (("2to1", (2, 1)), ("3to2", (3, 2))):
        rows = [r for r in cal["rows"] if r["up"] == up]
        ax[0].plot([r["tau"] for r in rows], [r["discharge_per_lane"] for r in rows], "o", alpha=0.5,
                   label=f"{up}→{down} lanes")
        ax[0].axvline(cal["tau"][key], ls=":", color="C0" if key == "2to1" else "C1")
        ax[1].plot([r["tau"] for r in rows], [r["pre_breakdown_per_lane"] for r in rows], "o", alpha=0.5,
                   label=f"{up}→{down} lanes")
    ax[0].axhline(1800, color="k", ls="--", lw=1, label="target (UNsim discharge)")
    ax[0].set(xlabel="Krauss tau (s)", ylabel="veh/h per lane", title="SUMO queue discharge at a lane drop")
    ax[1].set(xlabel="Krauss tau (s)", ylabel="veh/h per lane", title="SUMO highest 5-min flow before breakdown")
    ax[0].legend(fontsize=8)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_e2_calibration.png", dpi=130)
    plt.close(fig)

    # TTS per case
    cs = sc_["cases"]
    names = list(cs)
    fig, ax = plt.subplots(figsize=(13, 4.8))
    x = np.arange(len(names))
    ax.bar(x - 0.2, [cs[k]["sumo_tts_mean"] for k in names], 0.4, yerr=[cs[k]["sumo_tts_sd"] for k in names],
           label="SUMO (mean, sd over 10 seeds)", color="C7", capsize=2)
    ax.bar(x + 0.2, [cs[k]["unsim_tts"] for k in names], 0.4, label="UNsim", color="C0")
    ax.set_xticks(x, [f"{cs[k]['family']}\n{cs[k]['setting']}" for k in names], fontsize=7, rotation=30, ha="right")
    ax.set_yscale("log")
    ax.set(ylabel="total time spent (veh-h, log)", title="E2: total time spent per case")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_e2_tts.png", dpi=130)
    plt.close(fig)

    # lever effects
    eff = next(c for c in sc_["checks"] if c["test"] == "sign of every significant lever effect")["detail"]
    fig, ax = plt.subplots(figsize=(7, 6))
    for x_ in eff:
        ax.errorbar(x_["sumo_mean"], x_["unsim"], xerr=2 * x_["sumo_sd"], fmt="o",
                    color="C2" if x_["same_sign"] else "C3", capsize=2)
        ax.annotate(x_["effect"], (x_["sumo_mean"], x_["unsim"]), fontsize=6, xytext=(3, 3),
                    textcoords="offset points")
    lim = max(max(abs(x_["sumo_mean"]), abs(x_["unsim"])) for x_ in eff) * 1.1
    ax.plot([-lim, lim], [-lim, lim], "k:", lw=1)
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xscale("symlog", linthresh=50)
    ax.set_yscale("symlog", linthresh=50)
    ax.set(xlabel="SUMO ΔTTS (veh-h; bars ±2 sd)", ylabel="UNsim ΔTTS (veh-h)",
           title="E2: lever effects in both engines\n(green: same sign)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_e2_effects.png", dpi=130)
    plt.close(fig)

    # time series: E1 incident none, M7 vehicles and M8 outflow; braess open, S-A1 vehicles
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for i, (case, link, what, title) in enumerate((("e1_incident_none", "M3", "veh", "E1 incident: vehicles on M3"),
                                                   ("e1_normal_none", "M7", "veh", "E1 normal: vehicles on M7"),
                                                   ("braess_open", "S-A1", "veh", "Braess, bridge open: vehicles on S-A1"))):
        for r in mat["sumo"][case]:
            ax[i].plot(r["series"][link][what], color="C7", lw=0.5, alpha=0.5)
        ax[i].plot(uns[f"{case}|multipoint"]["series"][link][what], color="C0", lw=1.5, label="UNsim")
        ax[i].plot([], [], color="C7", label="SUMO seeds")
        ax[i].set(title=title, xlabel="minute", ylabel="vehicles")
        ax[i].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_e2_series.png", dpi=130)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = OUT / "e2_raw.json.gz"
    if "--score" not in sys.argv:
        WORK.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(WORKERS) as pool:
            print("calibration", flush=True)
            cal = calibrate(pool)
            print(json.dumps({k: cal[k] for k in ("tau", "at_tau")}, default=str)[:2000], flush=True)
            with open(OUT / "e2_calibration.json", "w", newline="\n") as f:
                json.dump(cal, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
            print("test matrix (SUMO)", flush=True)
            mat = run_matrix(pool, cal)
        with open(OUT / "e2_sumo_partial.json", "w", newline="\n") as f:  # kept if a later stage fails
            json.dump({"calibration": cal, "matrix": mat}, f,
                      default=lambda o: o.item() if hasattr(o, "item") else str(o))
        print("test matrix (UNsim)", flush=True)
        uns = run_unsim()
        with gzip.open(raw, "wt", encoding="utf-8") as f:
            json.dump({"calibration": cal, "matrix": mat, "unsim": uns}, f,
                      default=lambda o: o.item() if hasattr(o, "item") else str(o))
        (OUT / "e2_sumo_partial.json").unlink(missing_ok=True)
    with gzip.open(raw, "rt", encoding="utf-8") as f:
        d = json.load(f)
    cal, mat, uns = d["calibration"], d["matrix"], d["unsim"]
    sc_ = score(cal, mat, uns)
    for c in sc_["checks"]:
        v = c["value"]
        v = f"{v:.3g}" if isinstance(v, float) else v
        print(f"{'PASS' if c['pass'] else 'MISS'} [{c['kind']}] {c['test']}: {v}")
    print("VERDICT:", sc_["verdict"])
    figures(cal, mat, uns, sc_)
    with open(OUT / "e2_engine_agreement.json", "w", newline="\n") as f:
        json.dump({"experiment": "E2 UNsim vs SUMO agreement", "sumo": version(), "seeds": SEEDS,
                   "calibration": {k: cal[k] for k in ("tau", "at_tau", "unsim_wave_speed_kmh")
                                   if k in cal} | {k: v for k, v in cal.items() if k.startswith("discharge_by_tau")},
                   **sc_, "code_version": code_version()}, f, indent=2,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
