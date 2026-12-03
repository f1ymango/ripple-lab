# Ripple scenario specification v0.1 (v0.2 adds signals)

A scenario is one JSON file that says everything an experiment needs to know
about a road system: the network, demand, behaviour, events, levers, objective
and observation. Experiments and engines read scenarios; they should not
hard-code networks. Loader and validator:
[`ripple_lab/scenario.py`](../ripple_lab/scenario.py). Examples:
[`scenarios/braess.json`](../scenarios/braess.json) (E0) and
[`scenarios/e1_corridor.json`](../scenarios/e1_corridor.json) (E1, E1b).

**Built on GMNS.** Node and link fields use the names and meanings of the
[General Modeling Network Specification](https://zephyr-data-specs.github.io/GMNS/spec/link)
(v0.96), so networks can move between Ripple and GMNS tools. Fields GMNS does
not have start with `rpl_`. Locations along a link use GMNS's
[segment](https://zephyr-data-specs.github.io/GMNS/spec/segment) convention.
See [`tool-survey.md`](tool-survey.md) for why.

## Top level

| Key | Required | Meaning |
|---|---|---|
| `ripple_scenario` | yes | Spec version, `"0.1"`, or `"0.2"` for signal levers. |
| `name`, `description` | no | Human-readable. |
| `config` | yes | Units. v0.1 fixes them: `{"long_length": "km", "short_length": "m", "speed": "km/h", "time": "min", "flow": "veh/h", "crs": "local_km"}`. |
| `node` | yes | GMNS nodes. |
| `link` | yes | GMNS links, directed. |
| `demand` | yes | Trips entering the network. |
| `behaviour` | yes | How travellers choose routes. |
| `events` | no | Things that happen: incidents, works. |
| `levers` | no | What the operator can control. |
| `physics` | no | Engine parameters not tied to one link. |
| `objective` | no | What is being minimised, and guardrails. |
| `observation` | no | What the controller can see (`"oracle"` in v0.1). |
| `variants` | no | Named changes to the base scenario, e.g. `"incident"`. List-valued keys are appended to; object-valued keys are merged. |

## Network

**`node`**: `node_id` (required), `x_coord`, `y_coord` (local kilometres),
`name`.

**`link`**: GMNS fields `link_id`, `from_node_id`, `to_node_id`, `directed`
(must be `true`), `length` (km), `lanes`, `free_speed` (km/h), `capacity`
(veh/h **per lane**, as in GMNS), `facility_type` (`freeway`, `on_ramp`,
`off_ramp` or `road`).
Ripple extensions:

| Field | Meaning |
|---|---|
| `rpl_jam_density` | Jam density, veh/km per lane (default 150). |
| `rpl_storage` | On-ramp queue storage, vehicles. |
| `rpl_cost` | `{a, b, p}`: static travel time `a + b (x / (capacity · lanes))^p` minutes, for static assignment. |

## Demand

Each row: `origin_node_id`, `destination_node_id` (or `null` when behaviour
uses fixed splits), and either a constant `veh_h` or a `profile`
`{"minutes": [...], "veh_h": [...]}` (piecewise linear, zero after the last
point).

## Behaviour

`model` is one of:

- `fixed_splits`: drivers leave at each diverge in fixed shares, listed as
  `splits: [{from_link_id, to_link_id, share}]`. Used by the corridor engine.
- `dynamic_user_optimum`: reactive dynamic route choice (UNsim engine). Every
  `update_interval_s` (default 300) drivers are sent along the currently
  fastest route to their destination, judged on instantaneous link times
  estimated by `travel_time`: `average_density` (default; one density per
  link) or `multipoint` (ten segments per link; closer to the real queue on
  long links, see [route-choice-r1.md](route-choice-r1.md)). Optional
  `logit_temperature_s` spreads drivers over routes by a logit on route time
  (with `average_density` only). Every demand row needs a
  `destination_node_id`. Works with `physics.capacity_drop`, lane closures,
  ramp meters and ramp storage ([route-choice-r2.md](route-choice-r2.md)).
- `user_equilibrium`, `system_optimum`: route choice by equilibrium (static
  engine only).

## Segments, events and levers

A **segment** is `{link_id, start_lr, end_lr}`: a stretch of a link measured in
metres from its `from_node_id` (GMNS `ref_node_id`; v0.1 requires the link's
start).

**Events** add `type`, `start_min`, `end_min` to a segment. v0.1 type:
`lane_closure` with `lanes_open`.

**Levers** have a `lever_id` and a `type`:

| Type | Fields | Engine |
|---|---|---|
| `ramp_meter` | `link_id` (an on-ramp), optional `measure` segments | corridor |
| `speed_limit` | `area` segments, `measure` segments | corridor, UNsim, SUMO |
| `capacity`, `closure` | `link_id` | static (ripple scan) |
| `signal` (v0.2) | `node_id`; `stages: [{stage_id, link_ids}]` covering every incoming link of the node exactly once; `intergreen_s`, `min_green_s`; optional `max_green_s`, `cycle_s` | UNsim |

**Signals (v0.2, `"ripple_scenario": "0.2"`).** Phasing is approach-based: all
movements from an incoming link move in the same stage, at the link's
`capacity` (the saturation flow). Protected turns need separate bay links.
Signal times must be whole numbers of the engine step. Junctions with several
incoming and outgoing links read `fixed_splits` per incoming link (give the
shares from each incoming link to all but one outgoing link); signals need
`fixed_splits` behaviour in v0.2. Builders and plan:
[`ripple_lab/signal_scenarios.py`](../ripple_lab/signal_scenarios.py),
[signals-literature-and-plan.md](signals-literature-and-plan.md).

Levers say what *can* be controlled; an experiment chooses the controller.

## Physics, objective, observation

`physics`: `cell_length` (km), `capacity_drop` (fraction), `merge_priority`,
`coasting_density` (UNsim `drop="moving"` only: the density of the coasting
state as a share of the way from each link's critical density to its jam
density, default 20/130 ≈ 0.154, so 40 veh/km/lane on E1's freeway class;
it must be above 0; [plan](moving-jams-plan.md),
[decision](scenario-generators-plan.md#5-decisions-for-the-project-lead)).
`objective`: `primary` (`total_time_spent` or `total_travel_time`) and
`guardrails` (v0.1: `ramp_storage`). `observation`: `mode` (`oracle`).

## Engine support and rejection

Each converter refuses what its engine cannot represent, instead of quietly
simplifying it:

- **Static network** (`to_static_network`): every link needs `rpl_cost`; demand
  needs origin, destination and constant `veh_h`; behaviour must be an
  equilibrium model.
- **Corridor** (`to_corridor`): one chain of `freeway` links with the same
  free speed, per-lane capacity and jam density; link lengths and segments
  aligned to `cell_length`; ramps join or leave interior mainline nodes;
  `fixed_splits` behaviour.

- **SUMO** (`ripple_lab.engine_sumo`, E2): one edge per UNsim piece;
  `fixed_splits` as route distributions, `dynamic_user_optimum` through
  SUMO's rerouting device (no logit); lane closures and ramp meters; merges
  are zipper merges. Lane-level junction layout is not in the spec, so
  merges of more lanes into fewer lose capacity in SUMO
  ([e2-engine-agreement.md](e2-engine-agreement.md)).
- **UXsim** (`ripple_lab.engine_uxsim`): one link per UNsim piece; one
  global reaction time reproduces the reference link class's capacity and
  the other links are capped; `fixed_splits` as origin–destination demand
  on diverge-only networks, or as one enforced route per platoon where there
  are turning fractions at general nodes; `dynamic_user_optimum` as UXsim's
  DUO (no logit, no multipoint); lane closures and ramp meters; signals
  through the same signal state machine as UNsim (red sets the approach's
  outflow capacity to zero); speed limits as a change of free speed, so the
  slower crossing is simulated. Refuses the capacity drop unless told to
  ignore it ([uxsim-adapter.md](uxsim-adapter.md)).

The tests ([`tests/test_scenario.py`](../tests/test_scenario.py)) check that
both example files reproduce the hard-coded E0 and E1 inputs exactly,
including simulated metrics, and that malformed scenarios are rejected.

## Planned for later versions

Lane-group signal phases (GMNS has `signal_*` tables), turn movements, dynamic user
equilibrium, partial re-routing compliance, time-of-day sets (GMNS `link_tod`), partial
observation models, crowd spaces, and conversion to and from GMNS CSV files
and UNsim inputs.
