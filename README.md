# Ripple Lab

An open laboratory for **network-wide, behaviour-aware traffic control**:
what does a change to a road network (a ramp meter, a signal plan, a speed
limit, a lane closure) do to the *whole* network once drivers react, and how
can that be used to keep it moving?

Ripple Lab provides the engine, scenarios, reference controllers, benchmark
environments and a first "ripple map" for that question. Scope, method and
roadmap: [`docs/roadmap.md`](docs/roadmap.md).

**The idea behind it:** a system that understands how traffic flows has a
better chance of improving the flow. Physics supplies the rules we are sure of;
machine learning should find out how a particular city behaves, by watching it;
and what counts is whether the traffic gets better for it. That last step is
**not shown yet**. So far a learned control rule helps in simulation, but it
works by reflex ([where this stands](docs/understanding-plan.md#1-where-we-are)).

**Status:** v0.1.0, a research preview. Everything here is simulation; no
claim is made about real roads. The API may change between versions.

## What v0.1 contains

| Part | What it does |
|---|---|
| Engine | Link transmission model on [UNsim](https://github.com/toruseo/UNsim) (Python and JAX paths), extended with a capacity drop (standing queues, or moving jams with the inverted-lambda link model, [plan and results](docs/moving-jams-plan.md)), per-step link and node capacities, and restart from any state |
| Levers | Ramp metering with ramp storage, lane closures, speed limits, signals (fixed-time, actuated, max-pressure) |
| Behaviour | Fixed turning fractions or dynamic route choice from scenario files; multiplicative demand noise |
| Reference controllers | ALINEA ramp metering; fixed-time (Webster split), actuated, and max-pressure (Kouvelas et al. MP1, MP2) signals |
| Cross-check | SUMO adapter running the same scenario files (microscopic verification); UXsim adapter (mesoscopic; signals, speed limits, turning fractions, meters, closures) ([write-up](docs/uxsim-adapter.md)) |
| Scenarios | JSON files following the [Ripple scenario specification](docs/scenario-spec.md) (GMNS-based): Braess, two routes, Daganzo spillback, a motorway corridor, signal scenarios |
| Benchmark | Gymnasium and PettingZoo environments, scoring with a ramp-storage guardrail, leaderboard format and baseline rows ([format](docs/benchmark-format.md)) |
| Ripple map | Each lever's effect on every link, instantly and after drivers re-route, by perturbation |

## Since v0.1 (unreleased)

| Part | What it does |
|---|---|
| City districts | 48 street networks from OpenStreetMap, 17 cities, split by city into training, validation, held-out and reserve; generated demand ([checks](docs/scenario-generators-plan.md#7-stage-2-results-osm-districts-24-dec-2026)) |
| World model | Predicts UNsim's total travel time on districts it was never fitted to: a conserving link-transmission core with route response, in JAX and in C (10,000 to 90,000 rollouts per second on a desktop). It has no learned part: training added nothing once the physics was right ([E3](docs/e3-world-model.md)) |
| Whole-network ripple map | Every lever on every street in milliseconds, by perturbing the world model ([test](docs/ripple-map-gradient.md)) |
| Network supervisor | Every five minutes: replay, guess how the day may go on, screen every lever, combine, and act or HOLD; on top of a local control rule trained in the world model, which brings most of the gain so far ([E4](docs/e4-supervisor.md)) |
| More controllers | Perimeter gating, feedback speed limits, marginal-cost guidance, closure search |
| Signals in the environments | Signal levers in the Gymnasium and PettingZoo environments |

All of it is simulation on generated demand.

**Not yet:** signals on route-choice districts, any comparison with measured
traffic, and learned control of signals.

## Install

Python 3.12 or newer.

```bash
git clone https://github.com/f1ymango/ripple-lab.git
cd ripple-lab
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,env,fast,uxsim]"
python -m pytest                   # about 5 minutes on a laptop CPU
```

[SUMO](https://eclipse.dev/sumo/) (tested with 1.27.1) is needed only for the
cross-check and its experiments; those tests skip without it. Install it and
set `SUMO_HOME`.

UNsim is pinned because its API is young and the adapter uses a few of its
private names; upgrade it deliberately and rerun the tests.

## Quick start

Max-pressure against an equal-split fixed-time plan on a 2x2 signal grid:

```python
from ripple_lab.engine_unsim import Engine
from ripple_lab.scenario import load
from ripple_lab.signals import FixedTime, MaxPressure

sc = load("scenarios/signal_grid_2x2.json")
plans = {j: [26, 26] for j in ("J11", "J12", "J21", "J22")}  # green seconds per stage
for name, make in [("fixed-time", lambda e: FixedTime(e, plans)),
                   ("max-pressure", lambda e: MaxPressure(e))]:
    e = Engine(sc, dt_s=1.0)
    run = e.run(make(e), control_period_s=1.0)
    print(name, round(run.metrics["total_time_spent_veh_h"], 1))
# fixed-time 396.3
# max-pressure 154.7
```

The same corridor as a Gymnasium environment, with no control:

```python
import numpy as np
from ripple_lab.env import RippleEnv
from ripple_lab.scenario import load

env = RippleEnv(load("scenarios/e1_corridor.json"))
obs, info = env.reset(seed=0)
done = False
while not done:
    obs, reward, done, truncated, info = env.step(np.ones(env.action_space.shape))
print(info["episode"])  # total time spent, speed-limit delay, storage guardrail
```

## How results are produced

- Every experiment declares its known answers, tolerances and expected
  directions in a write-up **before** it runs.
- Tests that are not met stay in the record, with the decision taken on them.
- Every result file records the code that produced it: commit, whether the
  tree had uncommitted changes, and a SHA-256 over the sources
  ([`provenance.py`](ripple_lab/provenance.py)). Results from before the move
  to this repository record commits of the original repository; see
  [`docs/provenance-commit-map.md`](docs/provenance-commit-map.md).

Highlights so far:

- **Engine agreement (E2):** UNsim agrees with SUMO well enough to search
  with on the corridor, by a rule declared in advance; metering gains are
  reported with their sensitivity to the uncalibrated merge priority, and
  route-choice dynamics still differ between the two
  ([write-up](docs/e2-engine-agreement.md), [capacity drop in SUMO](docs/e2b-sumo-capacity-drop.md)).
- **Ripple map v1.1:** on levers the map is confident about, it matches SUMO
  perturbation (sign 0.85 / 0.84, rank correlation 0.88 / 0.89, instant /
  adapted); its "verify" flag does not yet catch enough of its misses
  ([write-up](docs/ripple-map-v1-1.md)).
- **Signals:** the Kouvelas et al. (2014) design is reproduced in direction:
  each fixed-time plan carries only the demand it was built for, while
  max-pressure carries both. On a 3x3 city grid max-pressure is behind
  Webster fixed-time at moderate demand and ahead at high demand, depending
  strongly on its decision interval
  ([write-up](docs/signals-literature-and-plan.md)).

All experiments, in order, with their scripts and results:
[`docs/research-log.md`](docs/research-log.md). Current phase and next steps:
[`COMPASS.md`](COMPASS.md).

## Layout

```
ripple_lab/scenario.py         scenario files: load, validate, convert to engines
ripple_lab/engine_unsim.py     network engine on UNsim (LTM; Python and JAX paths)
ripple_lab/engine_sumo.py      the same scenarios on SUMO (verification)
ripple_lab/signals.py          signal state machine and signal controllers
ripple_lab/control.py          ALINEA ramp metering; speed-limit control
ripple_lab/closed_loop.py      demand noise; plan tracking and MPC metering
ripple_lab/env.py              Gymnasium and PettingZoo environments
ripple_lab/ripple_dynamic.py   ripple map by perturbation (instant vs adapted)
ripple_lab/ripple.py           static ripple scan (user equilibrium)
ripple_lab/network.py          static networks, travel-time functions, OD demand
ripple_lab/assignment.py       user equilibrium and system optimum
ripple_lab/corridor.py         reference motorway cell transmission model
ripple_lab/lp_bound.py         optimal-control lower bound (relaxed CTM LP)
ripple_lab/known_answers.py    hand-derived answers for route-choice tests
ripple_lab/provenance.py       commit and source hash stamped on every result
scenarios/                     scenario files
experiments/                   one script per experiment; writes results/
results/                       generated by experiments only
docs/                          write-ups, literature, specification, roadmap
tests/                         known-answer and regression tests
```

## Related tools

Ripple Lab builds on [UNsim](https://github.com/toruseo/UNsim) and checks
against [SUMO](https://eclipse.dev/sumo/). Neighbouring open tools:
[sumoITScontrol](https://sumo.dlr.de/preprints/pre-print-3284.pdf) (classical
controllers on SUMO), [LightSim](https://arxiv.org/abs/2602.21852) (a fast
CTM simulator and benchmark for signal control), [RESCO](https://github.com/UnivOfAlabama-BittleResearchGroup/RESCO)
and LibSignal (signal-control benchmarks), [UXsim](https://github.com/toruseo/UXsim)
(mesoscopic simulation). The landscape and the gap Ripple targets are in
[roadmap section 6](docs/roadmap.md#6-existing-solutions-and-their-gaps).

## Origin

Ripple Lab started as the next phase of
[Ripple](https://github.com/f1ymango/ripple), a Hack4SDG 2026 project. It is
independent of that project's code and makes no claim about it.

## Citing and licence

Citation metadata: [`CITATION.cff`](CITATION.cff). MIT licence
([`LICENSE`](LICENSE)); dependencies keep their own licences.

City districts are built from map data © OpenStreetMap contributors, available
under the [Open Database License](https://www.openstreetmap.org/copyright). The
map extracts and the converted districts are not in the repository;
`scenarios/osm_districts.json` lists their sources, dates and checksums. Download
an extract to `data/osm/raw/<extract>.osm.pbf` and the district is built on first
use. The providers replace their extracts regularly, so a later download gives
slightly different streets. The two playback pages in `results/e4/` draw the
streets of two districts.
