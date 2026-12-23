"""Declare the OSM districts (scenarios/osm_districts.json): centres chosen by
place name before any traffic run, one radius rule, file checksums.

    python -m experiments.osm_districts

Needs the extracts in data/osm/raw/ (see SOURCES)."""

from __future__ import annotations

import datetime
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ripple_lab import osm

GEOFABRIK = {"hong-kong": "asia/china/hong-kong", "taiwan": "asia/taiwan", "centro": "europe/italy/centro"}
SOURCES = "https://download.bbbike.org/osm/bbbike/<City>/<City>.osm.pbf; https://download.geofabrik.de/<path>-latest.osm.pbf"
RADII_M, MAX_LINKS = (1100, 1000, 900, 800, 700, 600), 400
CENTRES = {  # split -> extract -> {district: (lat, lon)}
    "train": {
        "Barcelona": {"eixample": (41.3917, 2.1649), "gracia": (41.4036, 2.1530), "santmarti": (41.4045, 2.1930)},
        "Paris": {"etoile": (48.8738, 2.2950), "bastille": (48.8532, 2.3692), "italie": (48.8312, 2.3556)},
        "Tokyo": {"shibuya": (35.6595, 139.7005), "asakusa": (35.7118, 139.7966), "ginza": (35.6717, 139.7650)},
        "Chicago": {"loop": (41.8827, -87.6295), "wickerpark": (41.9088, -87.6776), "hydepark": (41.7995, -87.5965)},
        "London": {"camden": (51.5392, -0.1426), "city": (51.5134, -0.0890), "brixton": (51.4626, -0.1150)},
        "Berlin": {"mitte": (52.5219, 13.4060), "charlottenburg": (52.5050, 13.3040), "kreuzberg": (52.4990, 13.4180)},
        "Melbourne": {"cbd": (-37.8136, 144.9631), "fitzroy": (-37.7990, 144.9780), "stkilda": (-37.8640, 144.9820)},
        "BuenosAires": {"microcentro": (-34.6037, -58.3816), "palermo": (-34.5880, -58.4200), "caballito": (-34.6186, -58.4420)},
        "Singapore": {"orchard": (1.3048, 103.8318), "toapayoh": (1.3343, 103.8563), "bugis": (1.3000, 103.8560)},
    },
    "validation": {
        "Toronto": {"downtown": (43.6532, -79.3832), "annex": (43.6700, -79.4070), "leslieville": (43.6630, -79.3280)},
        "Prag": {"novemesto": (50.0780, 14.4250), "dejvice": (50.1005, 14.3950), "vinohrady": (50.0755, 14.4490)},
    },
    "held-out": {
        "hong-kong": {"aberdeen": (22.2480, 114.1700), "tuenmun": (22.3910, 113.9770), "mongkok": (22.3193, 114.1694)},
        "Utrecht": {"centrum": (52.0907, 5.1214), "west": (52.0920, 5.0900), "oost": (52.0850, 5.1400)},
        "centro": {"termini": (41.9010, 12.5010), "prati": (41.9090, 12.4640), "sangiovanni": (41.8860, 12.5090)},
    },
    "reserve": {
        "Rotterdam": {"centrum": (51.9200, 4.4780), "zuid": (51.8920, 4.4950)},
        "Lisbon": {"baixa": (38.7139, -9.1394), "saldanha": (38.7350, -9.1450)},
        "taiwan": {"daan": (25.0330, 121.5436), "zhongzheng": (25.0420, 121.5190)},
    },
}
CITY = {"Prag": "prague", "BuenosAires": "buenosaires", "hong-kong": "hongkong", "centro": "rome", "taiwan": "taipei"}


def pick(row):
    key, x, lat, lon = row
    G = osm.read_roads(osm.DATA / "raw" / f"{x}.osm.pbf", lat, lon, max(RADII_M) / 1000 + 0.6)
    for r in RADII_M:
        sc = osm.convert(G.copy(), lat, lon, r, key)
        if len(sc["link"]) <= MAX_LINKS:
            return key, r, len(sc["link"]), sum(n["node_id"][0] == "J" for n in sc["node"]), len(sc["demand"]), sc["rpl_osm"]
    raise ValueError(f"{key}: more than {MAX_LINKS} links at {r} m")


def main():
    raw = osm.DATA / "raw"
    rows = [(f"{CITY.get(x, x.lower())}-{d}", x, *ll, split) for split, cities in CENTRES.items()
            for x, ds in cities.items() for d, ll in ds.items()]
    with ProcessPoolExecutor(8) as ex:
        picked = list(ex.map(pick, [r[:4] for r in rows]))
    extracts = {}
    for x in dict.fromkeys(r[1] for r in rows):
        p = raw / f"{x}.osm.pbf"
        extracts[x] = {"source": "Geofabrik" if x in GEOFABRIK else "BBBike",
                       "modified": datetime.datetime.fromtimestamp(p.stat().st_mtime, datetime.UTC).strftime("%Y-%m-%d"),
                       "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    out = {"about": f"Districts for the world model (docs/e3-world-model.md). Radius rule: the largest of {RADII_M} m "
                    f"with at most {MAX_LINKS} links. Map data (c) OpenStreetMap contributors, ODbL.",
           "sources": SOURCES, "extracts": extracts,
           "districts": {r[0]: {"extract": r[1], "lat": r[2], "lon": r[3], "radius_m": p[1], "split": r[4]}
                         for r, p in zip(rows, picked)}}
    Path("scenarios/osm_districts.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for r, p in zip(rows, picked):
        print(f"{r[4]:10s} {p[0]:24s} r={p[1]:5d} links={p[2]:4d} junctions={p[3]:4d} od={p[4]:5d} "
              f"lanes tagged {p[5]['lanes_tagged_share']:.0%} speed {p[5]['speed_tagged_share']:.0%} "
              f"lane-km {p[5]['kept_lane_km']:.1f}->{p[5]['final_lane_km']:.1f} merged {p[5]['short_links_merged']}")


if __name__ == "__main__":
    main()
