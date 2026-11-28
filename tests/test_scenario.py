import copy
import json
from pathlib import Path

import pytest

from experiments.e1_metering import CORRIDOR, DEMAND, INCIDENT
from experiments.e1b_mainstream import LOOPS
from ripple_lab import scenario as spec
from ripple_lab.control import Alinea
from ripple_lab.corridor import simulate
from ripple_lab.examples import braess
from ripple_lab.ripple import scan

SCENARIOS = Path(__file__).resolve().parents[1] / "scenarios"


def raw(name):
    return json.loads((SCENARIOS / name).read_text(encoding="utf-8"))


def test_braess_file_reproduces_the_e0_network():
    net = spec.to_static_network(spec.load(SCENARIOS / "braess.json"))
    assert net == braess()
    flagged = {(e.link_id, e.lever) for e in scan(net) if e.counter_intuitive}
    assert flagged == {("A-B", "capacity"), ("A-B", "closure")}


def test_e1_file_reproduces_the_e1_corridor_exactly():
    cs = spec.to_corridor(spec.load(SCENARIOS / "e1_corridor.json"))
    assert cs.corridor == CORRIDOR
    assert cs.demand == DEMAND
    assert cs.incidents == ()
    assert cs.ramp_meter_measure == {18: 20}
    assert set(cs.speed_loops) == set(LOOPS)


def test_incident_variant_adds_the_e1_incident():
    cs = spec.to_corridor(spec.load(SCENARIOS / "e1_corridor.json", variant="incident"))
    assert cs.incidents == (INCIDENT,)


def test_simulating_from_the_file_matches_e1():
    cs = spec.to_corridor(spec.load(SCENARIOS / "e1_corridor.json", variant="incident"))
    from_file = simulate(cs.corridor, cs.demand, Alinea(measure_cells=cs.ramp_meter_measure),
                         cs.incidents, **cs.simulate_kwargs)
    direct = simulate(CORRIDOR, DEMAND, Alinea(measure_cells={18: 20}), (INCIDENT,))
    assert from_file.metrics == direct.metrics


@pytest.mark.parametrize("mutate, message", [
    (lambda s: s["link"][0].update(to_node_id="nowhere"), "unknown node"),
    (lambda s: s["link"][0].update(length=2.3), "whole number"),
    (lambda s: s.update(ripple_scenario="9.9"), "ripple_scenario"),
    (lambda s: s["config"].update(long_length="mi"), "units"),
    (lambda s: s["link"].append(dict(s["link"][0], link_id="M1")), "duplicate"),
    (lambda s: s["behaviour"].update(splits=[]), "split share"),
    (lambda s: s["link"][7].update(free_speed=80), "one free_speed"),
])
def test_corridor_scenarios_are_rejected_not_simplified(mutate, message):
    s = copy.deepcopy(raw("e1_corridor.json"))
    mutate(s)
    with pytest.raises(spec.ScenarioError, match=message):
        spec.to_corridor(spec.from_dict(s))


def test_unknown_variant_is_rejected():
    with pytest.raises(spec.ScenarioError, match="unknown variant"):
        spec.load(SCENARIOS / "e1_corridor.json", variant="snow")


def test_engines_refuse_the_wrong_behaviour_model():
    with pytest.raises(spec.ScenarioError, match="fixed_splits"):
        spec.to_corridor(spec.load(SCENARIOS / "braess.json"))
    with pytest.raises(spec.ScenarioError, match="static assignment"):
        spec.to_static_network(spec.load(SCENARIOS / "e1_corridor.json"))
