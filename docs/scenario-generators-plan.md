# Scenario generators: plan (Phase 2, benchmark row)

**Status: approved by the project lead as drafted, 3 Dec 2026** (all five
decisions in section 5, including the OSM downloads of stage 2). Stage 1
(decision 1 and grids) done 3 Dec 2026 ([results](#6-stage-1-results-3-dec-2026)).
Finding A (gridlock under `drop="moving"` only on one grid) explained: the
route-choice grids have a capacity cliff at a demand level of 1–1.05, under
both drops.

This plan covers the COMPASS row "Scenario library: textbook networks,
synthetic grids, OSM-built districts from several cities". The Phase 2 plan
([D3, D4](phase2-plan-world-model.md#d3-networks-and-the-city-split))
asks this row to do three things before the city list is fixed:
- build grids and OSM districts;
- measure UNsim's run time per district;
- propose the city list.

The dataset itself (randomised demand, incidents and levers, seeds and
counts) is a later row. This row builds the networks, plus one simple
declared demand so that they can be run, checked and timed.

## 1. What the engine requires of a generated scenario

All of these were checked in the code on 3 Dec 2026.

- **Step length.** UNsim refuses a step longer than L/u on any link
  (`unsim.py`, `finalize`). A 100 m street at 50 km/h needs Δt ≤ 7.2 s.
- **Moving jams.** `drop="moving"` also needs L ≥ |w| Δt on every road piece
  (van der Gun et al., eq. 31). |w| is the fastest backward speed.
- **Signals.** Signals need `fixed_splits` behaviour in spec v0.2. Route
  choice (`dynamic_user_optimum`) and signals cannot be in one scenario
  today.
- **Route choice** needs a destination on every demand row. With the drop,
  it needs UNsim's strict node FIFO.
- **UXsim.** The adapter must load every held-out scenario, because T4's
  yardstick and the timing run there. It refuses the capacity drop unless
  told to ignore it.

### Finding: the coasting density does not carry over to urban roads

The coasting density was approved as 40/150 of jam density, from E1's
freeway class. On urban classes it sits at or below the critical density:

| Class (free speed, capacity per lane) | k_C | k_S | Fastest backward speed \|w\| | Shortest piece at Δt 10 / 5 / 2 s |
|---|---:|---:|---:|---|
| 30 km/h, 1,500 veh/h | 50.0 | 40 | undefined (k_S ≤ k_C: refused) | — |
| 50 km/h, 1,800 veh/h | 36.0 | 40 | 71.2 km/h | 198 / 99 / 40 m |
| 70 km/h, 1,800 veh/h | 25.7 | 40 | 27.7 km/h | 194 / 97 / 39 m |
| 100 km/h, 2,000 veh/h (E1) | 20.0 | 40 | 25.0 km/h | 278 / 139 / 56 m |

(Jam density 150 veh/km/lane and a 10% drop throughout. The last column
also includes the free-flow limit L ≥ uΔt. Computed from the formulas in
`JaxModel._init_moving`.)

**Proposed (decision 1):**
- Define the coasting density as a share of the way from k_C to k_J. The
  default share is 20/130 ≈ 0.154, which gives exactly 40 veh/km/lane on
  E1's class, so E1 and every moving-jams result are unchanged.
- On every class |w| then stays below the free speed, so only L ≥ uΔt
  limits the step:

  | Class | k_S | \|w\| | Shortest piece at Δt 10 / 5 / 2 s |
  |---|---:|---:|---|
  | 30 km/h | 65.4 | 26.8 km/h | 83 / 42 / 17 m |
  | 50 km/h | 53.5 | 26.9 km/h | 139 / 69 / 28 m |
  | 70 km/h | 44.8 | 23.9 km/h | 194 / 97 / 39 m |
  | 100 km/h | 40.0 | 25.0 km/h | 278 / 139 / 56 m |
- The spec field `physics.coasting_density` changes meaning. Since only
  E1's class has used it, the M-tests and results stay valid. A known
  answer is added: E1's k_S stays 40.

## 2. Proposed design

### G1. Synthetic grids (`ripple_lab/generators.py`, `grid(seed, ...)`)

- n × n junctions, with n drawn from 3–10 (D3).
- Block length drawn per row and per column from 150–400 m.
- Two-way streets:
  - local streets at 50 km/h, 1 lane;
  - every third row and column is an arterial at 70 km/h with 2–3 lanes.
- Capacity is 1,800 veh/h/lane and jam density 150 veh/km/lane.
- Each edge junction has an entry and an exit link per outward side, as in
  `signal_scenarios.city_grid`.
- **Two behaviour families** (decision 2). Each scenario is one family,
  chosen by the seed:
  - **Route-choice grids:** `dynamic_user_optimum` with no signals; every
    junction uses UNsim's node model.
  - **Signal grids:** `fixed_splits` with every junction signalised, as
    in `city_grid`. Two stages, Webster timing from the generated demand,
    and turning fractions drawn around through 0.8 / left 0.1 / right 0.1.
- Grids are for training only (D3).

### G2. OSM districts (`ripple_lab/osm.py`, `district(city, centre, radius)`)

- **Fetch.** OSMnx's drive network within a circle of 0.6–1.1 km radius
  (about 1–4 km², D3).
  - The Overpass query is pinned to a snapshot date, so a rerun gets the
    same map. Pinning is to be confirmed in OSMnx's settings at stage 2.
  - Raw downloads are cached under `data/osm/`, outside `results/`.
- **Simplify.** OSMnx's simplification removes the degree-2 nodes.
  Intersections within 15 m are consolidated.
- **Short links.** A link shorter than the step allows (section 1) is
  merged into its downstream junction, and the merged length goes to the
  links leaving it. The count and the length moved are recorded per
  district.
- **Attributes.** Lanes and speed come from the `lanes` and `maxspeed`
  tags. Where tags are missing, a declared default table by `highway`
  class fills them, and capacity per lane always comes from that table.
  The share of links on defaults is recorded.
- **Boundary.** Each link cut by the circle becomes an entry or an exit,
  with an origin or destination node.
- **Behaviour.** Route choice, no signals. Nodes tagged
  `highway=traffic_signals` are kept as metadata (`rpl_signal_tagged`) for
  when signals and route choice can combine.
- **Licences** (decision 4):
  - OSMnx: MIT (to confirm from package metadata at install). It joins
    `pyproject.toml` as an optional `[osm]` extra, with its GeoPandas
    stack.
  - OSM data: ODbL. Its share-alike applies to derived databases that are
    made public.
  - Proposed: converted district networks stay out of git (a gitignored
    cache rebuilt from code, district list and snapshot date) until the
    release question is decided. The README attributes "© OpenStreetMap
    contributors".

### G3. Demand for checks and timing (not the dataset's)

- Origins are the entries; destinations are the exits.
- Gravity-like OD: weight ∝ the entry link's capacity × the exit link's
  capacity × exp(−distance / 1 km). There are no U-turns at the same
  boundary point.
- **Scaling:** an all-or-nothing free-flow loading sets the busiest link's
  volume-to-capacity ratio to 1.0. The dataset row draws its own target from
  0.5–1.3 (D4).
- **Profile:** a 10-minute ramp up, 20 minutes flat, a 10-minute ramp down,
  and 20 minutes empty. That makes 60 minutes in all, covering the 30-minute
  horizon.

### G4. Run time (D3)

- UNsim JAX, `drop="moving"`, route choice (or fixed splits for signal
  grids), 60 minutes simulated, on CPU.
- Per scenario, recorded:
  - wall-clock time, with compile time apart;
  - link and piece counts;
  - the step used;
  - the number of destinations.
- **Pilot:** grids 3×3 to 10×10, plus two districts from each of three
  training candidates. No held-out city is used for the pilot.
- From the pilot, the plan proposes a district size and a step. The city
  list and the counts are then fixed in the E3 write-up.

## 3. Declared tests (before any code runs)

| # | Test | Pass |
|---|---|---|
| S1 | Determinism: one seed and its parameters give byte-identical JSON; ten seeds give ten different networks | exact |
| S2 | Validity: every generated scenario passes `scenario.validate`, builds a UNsim `Engine` with `drop="moving"` at its chosen step, and meets both step rules of section 1 | all |
| S3 | Grid counts: n × n gives n² junctions, 4n(n−1) internal links, and 4n entries and 4n exits | exact |
| S4 | Connectivity: every demand row's destination is reachable from its origin | all |
| S5 | Conservation over a 60-minute run, on 20 grids and on every pilot district: every node and step to 1e-9 of the largest count; nothing negative; entered plus waiting equals demand (the M8 checker) | 1e-9 |
| S6 | Free-flow known answer: at 1% of the G3 demand, TTS equals Σ over OD pairs of demand × free-flow time of the shortest path | ±2% (one step per link of discretisation) |
| S7 | OSM conversion keeps the road: total lane-km after conversion within ±2% of the simplified OSMnx graph's, apart from the merged short links, which are reported | ±2% |
| S8 | UXsim loads and runs every pilot district (with the drop ignored, as the adapter requires) | all |
| S9 | Decision 1's known answer: E1's class still gets k_S = 40; M1–M11 and F1 pass unchanged | as declared there |

Reported, not tested:
- run times (G4);
- the share of OSM links on default attributes;
- the short links merged;
- the realised largest volume-to-capacity ratio in the UNsim run against
  the 1.0 target.

## 4. Stages

1. **Decision 1** (coasting density), then the grid generator, the G3
   demand, and S1–S6 and S9 on grids, with grid run times. No new
   dependencies.
2. **OSM builder** after decision 4: the `[osm]` extra, the snapshot pin,
   then S7–S8 on the pilot districts and their run times.
3. **Write-up:** run time against size, a proposed district size and step,
   and a proposed city list for training and validation (held-out cities as
   already decided: Hong Kong (Aberdeen, Tuen Mun), one Dutch city, one
   pattern-different city). The project lead fixes the list; the E3
   write-up then takes it.

## 5. Decisions for the project lead

1. **Coasting density (section 1):** a share of the way from k_C to k_J,
   default 20/130, so E1 is unchanged (proposed). Or keep the share of jam
   density and set it per class.
2. **Signals and route choice (G1):** two families, route-choice grids
   without signals and signal grids with fixed splits (proposed). The
   alternative is an engine row first, adding signals under route choice to
   UNsim's JAX step. That would be more realistic for cities but is new
   engine work, off the checklist.
3. **OSM districts without signals (G2):** route choice only, with signal
   tags kept for later (proposed, follows from 2).
4. **OSM dependency, data and licence (G2):** add OSMnx as an optional
   extra; fetch from the Overpass API with a pinned snapshot date; keep
   converted networks out of git until the release question is decided
   (proposed).
5. **Pilot cities for the run-time measurement:** three training candidates
   of different street patterns. Suggested: Barcelona (grid, Eixample),
   Paris (radial) and Tokyo (irregular). The full list follows the pilot.

## 6. Stage 1 results (3 Dec 2026)

Code: [generators.py](../ripple_lab/generators.py),
[tests](../tests/test_generators.py),
[experiment](../experiments/scenario_generators.py); results in
[grids.json](../results/scenario_generators/grids.json). All runs are UNsim
JAX with `drop="moving"`, 60 minutes simulated, on CPU (24 logical cores).

### Decision 1

The coasting density is now a share of the way from k_C to k_J
(`COASTING_SHARE = 20/130`). S9 passes: E1's class keeps k_S = 40 veh/km/lane
(to 1e-12). M1–M11 and F1 pass unchanged (26 of 26).

### Declared tests

| # | Result |
|---|---|
| S1 | Pass: seeds 0 and 7 give identical JSON; seeds 0–9 give ten different networks |
| S2 | Pass on seeds 0–5 |
| S3 | Pass for n = 3, 5, 10 in both families |
| S4 | Pass on seeds 0–9 |
| S5 | Pass on all 36 grids run: the twenty declared (seeds 0–19, n = 4–10; 13 signal grids, 7 route-choice grids) and the 16 timing grids. The test suite runs two 3×3 grids; the experiment runs the rest |
| S6 | Pass on 4×4 route-choice grids, seeds 1 and 4. Run on route-choice grids only: signal grids add red time by design, so the free-flow answer does not apply to them |
| S7, S8 | Stage 2 (OSM districts) |
| S9 | Pass |

The generator tests take about 5 minutes (29 tests, 305 s), which adds that
much to the full suite.

### Run time (G4)

Warm time is the median of three runs after the first; the first run
includes JAX compilation.

| n × n | Links | Route choice: step, first, warm | Signals: step, first, warm |
|---|---|---|---|
| 3 | 48 | 5 s, 4.7 s, 0.29 s | 5 s, 3.7 s, 0.66 s |
| 4 | 80 | 10 s, 3.8 s, 0.15 s | 5 s, 4.4 s, 0.79 s |
| 5 | 120 | 5 s, 7.2 s, 0.54 s | 5 s, 5.3 s, 0.93 s |
| 6 | 168 | 5 s, 8.0 s, 0.66 s | 5 s, 6.5 s, 1.11 s |
| 7 | 224 | 5 s, 8.7 s, 0.86 s | 5 s, 8.0 s, 1.31 s |
| 8 | 288 | 5 s, 10.9 s, 1.30 s | 5 s, 9.8 s, 1.57 s |
| 9 | 360 | 5 s, 13.3 s, 1.38 s | 5 s, 11.8 s, 1.84 s |
| 10 | 440 | 5 s, 16.0 s, 1.98 s | 5 s, 14.4 s, 2.17 s |

- **Scaling:** warm time grows about linearly with links. At a 5 s step it is
  about 4.5–5 ms per link per simulated hour on the 10×10 grids.
- **Step:** 5 s on every grid but one: the 4×4 route-choice grid gets 10 s.
  - The shortest arterial block (70 km/h) sets the step. It takes 8.2–8.7 s
    to cross on the other grids and 10.3 s on the 4×4.
  - The 4×4 signal grid stays at 5 s because the 5 s intergreen must be a
    whole number of steps.
- **Repeatability:** a spot check after the run gave 10×10 warm times of
  2.36 s (route choice) and 2.28 s (signals), and a 5×5 route-choice warm
  time of 0.59 s. These are within 20% of the table.
- **Timing caveats:**
  - An earlier run (overwritten) gave times 4–9 times longer while the
    machine was shared with other work. The table is from a quiet machine.
  - The machine slept from 03:32 to 15:35 during this run. No timing shows a
    jump, and the three warm runs of each grid agree within 12%.

### Demand as realised

- **Route-choice grids:**
  - The largest link volume-to-capacity ratio over minutes 10–30 is
    0.89–1.00 (target 1.0).
  - TTS is 0–15% above the free-flow TTS.
- **Signal grids:**
  - G3 scales them so that the busiest approach's Webster degree of
    saturation is 1. Their plain link volume-to-capacity ratio is therefore
    0.39–0.47.
  - TTS is 2.6–4.5 times the free-flow TTS, which includes red time.

### Findings

**A. Gridlock under `drop="moving"` only (route-choice 3×3, seed 103):
explained 3 Dec 2026. It is not an engine fault: the grid sits on a
capacity cliff, and `drop="moving"` falls off it one notch earlier.**

| Link model | TTS (veh·h) | Left waiting (veh) |
|---|---|---|
| None | 190.2 | 0 |
| `"ltm"` | 190.5 | 0 |
| `"moving"` | 1,306.5 | 634.8 |

How it starts ([cliff.json](../results/scenario_generators/cliff.json),
cascade part):
- **Step 227 (18.9 min), the same under both drops.** J1_1-J2_1, a
  two-lane arterial carrying 3,254 veh/h, is held at J2_1 by 14 veh/h.
  - Under `"ltm"` the queue stays local and clears at step 362.
  - Under `"moving"` the link's inflow is 0.4% above q_D = 3,240 veh/h. So
    its jam emits the coasting state. This is van der Gun et al. (2017),
    eq. 29 and Algorithm 5. By their Corollary 1, it happens only when the
    inflow exceeds q_D.
- **Step 239.** The coasting front reaches the link's entry and cuts its
  intake to 3,043 veh/h for one step, about 0.3 vehicles.
  - Under Algorithm 7 an incoming link sends either all its demand or at
    most q_D. So this one-step shortfall holds J0_1-J1_1, which drops and
    emits its own coasting state.
  - The breakdown spreads from junction to junction (inJ2_1S at step 242;
    three links at J0_1 at step 271). By minute 44 the links around the
    centre blocks are full and lock one another.

**The engine follows the paper.** The paper's text was checked against the
code, and the algebra agrees: with a steady inflow at or below q_D, our
coasting constraint never binds before the ordinary jam look-back takes
over (Corollary 1). Flows between q_D and capacity are metastable in this
model, and any hold sets off a breakdown. G3 scales each grid so that its
busiest link runs at capacity, which puts arterials inside that band.

**It is a cliff on every route-choice grid tried, under both drops**
(cliff.json, levels part; vehicles left waiting at 60 minutes):

| Grid | `"ltm"` 1.00 | `"moving"` 1.00 | `"ltm"` 1.05 | `"moving"` 1.05 | `"ltm"` 1.20 | `"moving"` 1.20 |
|---|---:|---:|---:|---:|---:|---:|
| 3×3 | 0 | 634.8 | 2,892.9 | 3,340.8 | — | — |
| 4×4 | 0 | 0 | 464.6 | 600.6 | 3,361.1 | 3,691.9 |
| 5×5 | 0 | 0 | 1,261.3 | 817.2 | 4,440.7 | 3,525.4 |
| 6×6 | 0 | 0 | 804.4 | 787.8 | 3,934.3 | 4,309.5 |

- On the 3×3 grid, both drops give the free-flow TTS at 0.80–0.95.
- From 1.05, every grid locks under both drops.

**Consequence for the dataset row (not this row).** The dataset's demand
draw of 0.5–1.3 (D4) would leave most route-choice grids above 1 in
gridlock under either drop. Gridlock within the hour may be wanted (it is
what ripple maps must not miss) or may need a narrower draw for grids.
This is for the dataset row's plan to decide, with these numbers. A likely
amplifier is the strict node FIFO that UNsim's route choice requires: a
blocked turn stops every turn behind it. This was not tested.

**B. Gridlock on small signal grids, the same under every link model.**

| Grid | Left waiting (veh), under no drop, `"ltm"` and `"moving"` |
|---|---|
| Signals 3×3 (seed 103) | 49.6 |
| Signals 4×4 (seed 104) | 258.2 |

- The results agree to 1e-9 across the three link models, so this is the
  scenario's own behaviour (a fixed-time plan at a degree of saturation of 1
  with fixed splits), not the jam model's.
- The mechanism was not examined. The dataset draws its own demand level
  (0.5–1.3, D4), so such cases will occur there too and need flagging rather
  than avoiding.

## 7. Stage 2 results: OSM districts (24 Dec 2026)

48 districts of 17 cities in `scenarios/osm_districts.json`
(`ripple_lab/osm.py`, `experiments/osm_districts.py`), of which the 33
training and validation districts were checked here
([script](../experiments/osm_checks.py),
[results](../results/scenario_generators/districts.json)). Changes to G2,
decided under the overnight delegation: extracts from BBBike and Geofabrik
instead of Overpass, motorway to unclassified streets only, and the largest
radius from 1,100 m down that gives at most 400 links
([log](overnight-2026-12-24.md#delegated-decisions)).

| | min | median | max |
|---|---:|---:|---:|
| Links | 39 | 120 | 382 |
| Junctions | 13 | 44 | 153 |
| Origin-destination pairs | 68 | 274 | 1,616 |
| Lane-km | 18 | 43 | 99 |
| Share of lane counts tagged in the map | 35% | 88% | 100% |
| Share of speed limits tagged | 0% | 96% | 100% |
| One hour on UNsim, warm (s) | 0.2 | 0.7 | 4.4 |

- **S2, S4, S6, S7 and S8 pass** on all 33: conversion runs, every trip has a
  way, 1% demand gives the free-flow time to 1e-7, lane-km within 0.2% of the
  simplified map, and UXsim loads and runs every district.
- **S5 fails as declared on five districts** (Italie, Shibuya, City of London,
  Brixton, Melbourne CBD): the bound is 1e-9 of the largest count, the largest
  gap at a junction is 1.3e-6 vehicles, and it closes by the end of the run.
- **UNsim and UXsim part ways on some districts.** Total time spent on the
  same demand differs by less than 20% on 22 of 33; on the others UXsim gives
  0.7 to 5.9 times UNsim's, the largest where one of the two locks up and the
  other does not (Nove Mesto, Vinohrady, Kreuzberg). Demand near capacity is a
  cliff, and the two engines do not fall off it at the same place.
- Untagged lanes and speeds, and all capacities, come from one table by road
  class (`DEFAULTS` in `osm.py`), the same for every city; Hyde Park has no
  tagged speeds at all. These networks are
  shaped like the cities; they are not models of their traffic.
