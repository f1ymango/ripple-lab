"""District conversion on a street map made by hand (no download needed)."""

import math

import pytest

nx = pytest.importorskip("networkx")
pytest.importorskip("osmnx")

from ripple_lab import osm  # noqa: E402

LAT, LON = 41.39, 2.16


def town(step_m=200.0, n=9):
    """n x n two-way streets, ``step_m`` apart, with one blind alley."""
    G = nx.MultiDiGraph(crs="epsg:4326")
    at = lambda i, j: {"x": LON + (i - n // 2) * step_m / (111200 * math.cos(math.radians(LAT))),  # noqa: E731
                       "y": LAT + (j - n // 2) * step_m / 111200}
    for i in range(n):
        for j in range(n):
            G.add_node(i * n + j, **at(i, j))
    way = 0

    def street(a, b, metres=step_m):
        nonlocal way
        way += 1
        for x, y, rev in ((a, b, False), (b, a, True)):
            G.add_edge(x, y, osmid=way, highway="secondary", oneway=False, reversed=rev, length=metres, lanes="4", maxspeed="50")

    for i in range(n):
        for j in range(n):
            if i + 1 < n:
                street(i * n + j, (i + 1) * n + j)
            if j + 1 < n:
                street(i * n + j, i * n + j + 1)
    G.add_node(999, x=at(4.5, 4)["x"], y=at(4, 4.5)["y"])
    street(4 * n + 4, 999, 120.0)
    return G


@pytest.fixture(scope="module")
def sc():
    return osm.convert(town(), LAT, LON, 500.0, "town")


def test_streets_kept(sc):
    inner = [l for l in sc["link"] if l["from_node_id"][0] == "J" and l["to_node_id"][0] == "J"]
    # junctions within 500 m on a 200 m grid: 21; street pieces between them: 32, both ways
    assert sum(n["node_id"][0] == "J" for n in sc["node"]) == 21
    assert len(inner) == 64
    assert all(l["lanes"] == 2 and l["free_speed"] == 50 and l["length"] == pytest.approx(0.2, abs=2e-3) for l in inner)


def test_every_cut_street_is_an_entry_and_an_exit(sc):
    entries = [l for l in sc["link"] if l["from_node_id"][0] == "O"]
    exits = [l for l in sc["link"] if l["to_node_id"][0] == "D"]
    assert len(entries) == len(exits) == 4 * 21 - 64


def test_lane_km_kept(sc):
    r = sc["rpl_osm"]
    assert r["final_lane_km"] == pytest.approx(r["kept_lane_km"], rel=0.02)
    assert r["lanes_tagged_share"] == 1.0


def test_short_links_are_merged_and_keep_their_lane_km():
    s = osm.convert(town(step_m=60.0), LAT, LON, 150.0, "small")
    r = s["rpl_osm"]
    assert r["short_links_merged"] > 0
    assert r["final_lane_km"] == pytest.approx(r["kept_lane_km"], rel=0.02)


@pytest.mark.parametrize("tags,want", [
    ({"highway": "primary", "oneway": True}, (2, 50.0, 1800.0, False, False)),
    ({"highway": "tertiary", "oneway": False, "lanes": "3"}, (1, 40.0, 1600.0, True, False)),
    ({"highway": "secondary", "oneway": True, "lanes": "3", "maxspeed": "30 mph"}, (3, 50.0, 1800.0, True, True)),
    ({"highway": "secondary", "oneway": False, "lanes": "3", "lanes:forward": "2", "lanes:backward": "1", "reversed": True},
     (1, 50.0, 1800.0, True, False)),
])
def test_attributes(tags, want):
    assert osm.attributes(tags) == want


def test_the_order_of_mixed_tags_does_not_matter():
    """OSMnx passes the values of a merged street through a set."""
    a = {"highway": ["primary", "tertiary"], "oneway": True, "lanes": ["3", "2"], "maxspeed": ["50", "30"]}
    b = {k: v[::-1] if isinstance(v, list) else v for k, v in a.items()}
    assert osm.attributes(a) == osm.attributes(b) == (2, 40.0, 1600.0, True, True)
