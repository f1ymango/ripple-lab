"""Error bars for the world model (E3, T5), fitted on the validation cases:
conformal scaling of the spread between trained corrections.

    python -m experiments.e3_bands data/world_models/pilot2-h8/seed0.npz,...

The floors are chosen by cross-city test: fitted on Toronto, checked on
Prague, and the other way round; the smallest mean width whose coverage is
within 85-95% both ways. Writes models/world_model_bands.json and the
corrections used, models/spread_<k>.npz."""

from __future__ import annotations

import json
import sys

import jax
import numpy as np

from experiments import e3
from ripple_lab import closure
from ripple_lab import world_data as data


def main():
    jax.config.update("jax_compilation_cache_dir", "data/jax_cache")
    files = sys.argv[1].split(",")
    members = [closure.load(f)[0] for f in files]
    names = data.names("cases-validation")
    raw = {}
    for name in names:  # predictions once, floors after
        t = data.load("cases-validation", name)
        raw[name] = (t, e3.predict(t, [None])[0], e3.predict(t, members))
    city = lambda k: k.split("-")[0]  # noqa: E731
    best = {}
    for kind, floors in (("J", (0.001, 0.002, 0.005, 0.01, 0.02, 0.05)), ("count", (0.02, 0.05, 0.1, 0.2, 0.5, 1.0))):
        for fl in floors:
            b = {"floor_J": fl, "floor_count": fl}
            s = {k: e3.scores(*v, b) for k, v in raw.items()}
            q, inside = {}, []
            for a in ("toronto", "prague"):
                x = np.concatenate([np.ravel(s[k][f"{kind}_score"]) for k in names if city(k) == a])
                q[a] = float(np.quantile(x, 0.9))
            for a, other in (("toronto", "prague"), ("prague", "toronto")):
                x = np.concatenate([np.ravel(s[k][f"{kind}_score"]) for k in names if city(k) == other])
                inside.append(float(np.mean(x <= q[a])))
            allq = float(np.quantile(np.concatenate([np.ravel(s[k][f"{kind}_score"]) for k in names]), 0.9))
            width = allq * float(np.mean([np.mean(s[k][f"{kind}_width"]) for k in names]))
            ok = all(0.85 <= c <= 0.95 for c in inside)
            print(kind, "floor", fl, "q", round(allq, 3), "mean half-width", round(width, 4), "cross-city coverage", np.round(inside, 3), "ok" if ok else "")
            if ok and (kind not in best or width < best[kind][2]):
                best[kind] = (fl, allq, width)
            best.setdefault(f"any_{kind}", (fl, allq, width))
    pick = {k: best.get(k, best[f"any_{k}"]) for k in ("J", "count")}
    out = {"floor_J": pick["J"][0], "q_J": pick["J"][1], "floor_count": pick["count"][0], "q_count": pick["count"][1],
           "members": [f"models/spread_{i}.npz" for i in range(len(members))]}
    for i, m in enumerate(members):
        closure.save(f"models/spread_{i}.npz", [m])
    json.dump(out, open("models/world_model_bands.json", "w"), indent=1)
    print(out)


if __name__ == "__main__":
    main()
