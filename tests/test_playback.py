import json
import re

from ripple_lab.control import Alinea
from ripple_lab.corridor import Corridor, Demand, OnRamp, Profile, simulate
from ripple_lab.playback import write_playback


def test_playback_page_embeds_the_runs(tmp_path):
    c = Corridor(lanes=(3,) * 8, on_ramps=(OnRamp(4),))
    d = Demand(Profile((0, 30), (5000, 5000)), (Profile((0, 30), (1200, 1200)),))
    runs = {"s": {"No control": simulate(c, d), "ALINEA": simulate(c, d, Alinea())}}
    out = tmp_path / "p.html"
    write_playback(out, "t</script>", c, runs, {"s": "S"}, free_flow_veh_h=1.0)
    html = out.read_text(encoding="utf-8")
    payload = re.search(r"const DATA = (\{.*?\});\n", html).group(1)
    data = json.loads(payload)
    sc = data["scenarios"]["s"]
    assert set(sc["runs"]) == {"No control", "ALINEA"}
    for run in sc["runs"].values():
        assert len(run["speed"]) == sc["frames"]
        assert all(len(row) == 8 for row in run["speed"])
    assert "</script>" not in payload  # cannot close the script tag early
    assert "<title>t&lt;/script&gt;</title>" in html
