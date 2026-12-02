# UXsim adapter: plan, declared tests and results

**Date:** 2 Dec 2026. **Phase 2, layer L0.** Checklist row "UXsim mesoscopic
adapter, same scenario spec (licence checked)". **Purpose:** run Ripple
scenario files on UXsim. Phase 2 needs it twice:
- as the speed reference for exit test 2;
- as the cross-engine yardstick (T4) in E3.

The approved Phase 2 plan
([note](phase2-plan-world-model.md#decision-2-dec-2026)) also asks this row to
measure UXsim's Python and C++ modes on our scenarios, before the timing
protocol relies on either.

**Status (2 Dec 2026):** stage 1 declared below, then built and run; see
[results](#5-results-2-dec-2026).
- Known answers: U1–U6, U8 and U9 pass in both modes. U7 is not met
  (platoon granularity); a whole-run U7b, added afterwards, passes.
- UXsim matches UNsim within about 1% where there is no route choice to
  make, and differs by about 20% on the two route-choice networks.
- UXsim's C++ mode is 30–97x faster than its Python mode.
- Stage 2 (signals, speed limits, turning fractions) is not started.

## 1. UXsim as installed

- **Version and licence:** UXsim 1.15.1 from PyPI. MIT (package metadata and
  `__license__`). The Windows wheel ships the compiled C++ engine
  (`uxsim_cpp.cp313-win_amd64.pyd`), selected with `World(cpp=True)`; the
  pure-Python engine is the default. A `threads` argument runs one C++
  simulation on several threads.
- **Model** (read from `uxsim.py` and `trafficpp/traffi.cpp`):
  - Newell's simplified car-following on platoons of `deltan` vehicles.
  - A vehicle moves at the free speed u, or stops at its leader's previous
    position minus the platoon's jam spacing, whichever is smaller.
  - The time step is `DELTAT = reaction_time x deltan`.
- **The diagram is global, not per link:**
  - Each link's backward-wave speed is w = 1 / (τ_lane κ), with
    τ_lane = reaction_time / lanes. The car-following lag is the world's
    `DELTAT`.
  - Capacity therefore follows from u, the jam density κ and the **one global
    reaction time**: q* = u w κ / (u + w).
  - A per-link `tau` exists as an attribute, but the C++ car-following uses
    the world's time step, so setting it changes nothing.
  - The per-link levers are free speed, jam density, lanes, and the
    `capacity_out` / `capacity_in` caps at the link's ends. Both caps can be
    changed between steps.
- **Routing:**
  - Vehicles route by destination with dynamic user optimum (DUO).
  - Route preferences update every `duo_update_time` s, with smoothing
    weight `duo_update_weight` and cost noise `duo_noise`.
  - There are no diverge ratios or turning fractions. A route can be forced
    per vehicle (`enforce_route`).
- **Merges:** per-link `merge_priority`, as relative weights.
- **No capacity drop** of any kind.

## 2. Converter (stage 1)

The adapter reads the scenario through the UNsim engine's parser, as the SUMO
adapter does, so pieces, demand rates, closures, meters and merge priorities
are identical. It then builds a UXsim world:

- **Links and pieces:**
  - One UXsim link per UNsim piece, so measurements line up.
  - Ramps keep their scenario length. Their waiting vehicles are measured as
    N_U(t − L/u) − N_D(t), the same stop-line queue the UNsim engine reports,
    so the free traversal is not counted as queue.
- **Diagram:**
  - The global reaction time is chosen as the **smallest** τ that reproduces
    some link's capacity: τ = min over links of 1/q_l − 1/(u_l κ_l), per
    lane. That link class gets exactly UNsim's triangular diagram (same u, κ,
    q, hence the same w).
  - Every other link would then have natural capacity at or above its target.
    It is capped to its scenario capacity with `capacity_out` and
    `capacity_in`. Its free speed, jam density and capacity match; its wave
    speed is steeper than UNsim's. This difference is reported per scenario.
- **Demand:**
  - The UNsim engine's per-step rates, one UXsim demand window per run of
    equal rates.
  - `fixed_splits` become origin–destination demand: each origin's paths to
    the sinks, with the product of the diverge shares, as in the SUMO adapter.
    Stage 1 requires each sink to be reached by one path only, and only
    diverge ratios (no general turning-fraction nodes); anything else is
    refused.
- **Dynamic user optimum:**
  - `duo_update_time` is the scenario's `update_interval_s`.
  - Weight 1.0 (drivers take the currently fastest route, as in the UNsim
    engine's DUO).
  - Noise 0.
  - The logit variant is refused.
- **Merge priority:** UNsim's weights (mainline p/(1 − p) against 1 for
  on-ramps).
- **Lane closures** cap the closed pieces at lanes open x lane capacity (or the
  FHWA value under `closure_capacity`), as the UNsim engine does.
- **Ramp meters:** `capacity_out` of the ramp is set each control period to
  the commanded rate. Controllers see the same `Observation` as on UNsim
  (lane densities, ramp waiting, ramp demand, link vehicles).
- **Refused in stage 1:**
  - `physics.capacity_drop` (UXsim has none), unless the caller passes
    `ignore_capacity_drop=True`, which the run records;
  - `signal` levers;
  - a controller setting a speed limit. Speed-limit levers may be listed in
    the scenario, as E1's are; they stay unset. (Amended after the first
    run: refusing the scenario outright would have refused E1.)
  - general turning fractions.

  These come in stage 2 of this row (signals: UXsim's node signals; speed
  limits: a real change of free speed), with their own declared tests.
- **Outputs:** the same metrics as the UNsim engine's `Run`:
  - total time spent = vehicles on road pieces + ramp waiting + vehicles
    waiting at origins (generated demand not yet entered), in veh-h;
  - vehicles left at the horizon;
  - link inflow, outflow and vehicles over a window.
- **Origin queue:** cumulative demand minus cumulative entries into the
  origin's first pieces. Because UXsim releases whole platoons, this can be
  off by up to one platoon (`deltan` vehicles) per origin at any instant.

## 3. Tests declared before any run (2 Dec 2026)

Known answers, each in `tests/test_engine_uxsim.py`. Both modes (Python and
C++) unless marked.

| # | Test | Pass if |
|---|---|---|
| U1 | Conservation: vehicles generated = vehicles finished + on links + waiting at origins, at every step | exact (whole platoons) |
| U2 | Free flow: one 2 km link at 100 km/h, demand well below capacity | link travel time within one time step of 72 s |
| U3 | Diagram: the reference link class's UXsim capacity equals its scenario capacity | within 0.5% (computed from the chosen τ) |
| U4 | Bottleneck: a 3-lane link into a 2-lane link, demand above the 2-lane capacity | measured discharge over a 20 min window within ±3% of 2 x 2,000 veh/h |
| U5 | Capped link: a link capped below its natural capacity discharges at the cap | within ±3% |
| U6 | Stepping: a run in 60 s chunks equals one uninterrupted run | identical cumulative counts |
| U7 | Fixed splits: off-ramp flows follow the E1 diverge shares in free flow | within ±3% of the share x upstream flow |
| U8 | Refusals: capacity drop, speed limits, signals, logit, turning fractions | `ScenarioError` |
| U9 | Python and C++ modes on E1 (no drop, no control) | total time spent within ±1% of each other |

**Cross-engine comparison (reported, with the E2 tolerances as the
expectation, not as a pass condition for this row).** On E1 (normal and
incident, both engines without the capacity drop), `two_routes`,
`braess_dynamic` and `daganzo_spillback`, compare total time spent and
bottleneck discharge, UXsim against the UNsim engine. Expected, by E2's
tolerances:
- TTS within ±15%;
- discharge within ±5%.

Misses are recorded, not tuned away: they become the first measurement of
the UNsim–UXsim gap that T4 uses.

**Speed (exploratory; the exit's protocol comes later with E3):**
- Wall-clock of one run, Python mode against C++ mode, each the median of 5
  runs after one warm-up.
- Scenarios: E1 normal, `braess_dynamic`, and synthetic grids of 5x5 and
  10x10 (DUO, uniform demand at moderate load).
- Single thread, then C++ with `threads=-1`.
- Reported as measured.
- The README's figure (about 30 s against under 1 s for 60,000 vehicles on a
  10 km grid) is not assumed.

## 3b. Stage 2: signals, speed limits, turning fractions (declared 2 Dec 2026, before any run)

The project lead chose stage 2 before moving jams.

**Converter:**
- **Turning fractions:**
  - When the scenario has fixed splits at a general node (several incoming
    and outgoing links), each platoon gets a full route, enforced with
    UXsim's `enforce_route`.
  - The route is built at generation time, in departure order. At each node
    the platoon takes the outgoing link "owed" the most for the incoming link
    it arrives on: the largest `share x platoons so far − platoons sent`.
  - So the shares hold per incoming link, within one platoon at every
    instant, with no randomness.
  - Routes may revisit a link; UXsim follows a route by its count of links
    travelled.
  - Diverge-only networks keep stage 1's origin–destination demand.
- **Signals:**
  - Our own `SignalState` machine (minimum green, intergreen, the
    controller's requested stage), so both engines run the same switching
    logic.
  - It advances on the parser's step (1 s for signal scenarios). UXsim runs
    one step at a time; at each UXsim step the signal is advanced to that
    step's start time.
  - Red and intergreen set `capacity_out = 0` on the approach's last piece;
    green restores the piece's base capacity.
  - Switch times are therefore quantised to UXsim's step: `deltan x τ`,
    1.52 s at `deltan = 1` on the 50 km/h, 1,800 veh/h roads.
  - Signal scenarios run with `deltan = 1`. Platoons of 5 would pass whole
    platoons through short greens.
- **Speed limits:**
  - A controller's limit v changes the free speed of the lever's pieces
    (`change_free_flow_speed`).
  - With one global reaction time, the capacity becomes
    c(v) = v w κ / (v + w) with the same w. For the reference link class this
    is UNsim's c(v) exactly, and vehicles also cross more slowly.
  - That slower crossing is **simulated** in UXsim, whereas UNsim reports it
    separately (`limit_delay_veh_h`). Comparisons use UNsim's TTS plus its
    limit delay.
- **Observation:** controllers also see stop-line queues, stop-line
  arrivals, link vehicles, signal states and origin queues, as on UNsim, so
  the existing fixed-time, actuated and max-pressure controllers run
  unchanged.

**Known answers** (`tests/test_engine_uxsim.py`, both modes):

| # | Test | Pass if |
|---|---|---|
| S1 | A stage held red never discharges | zero outflow from its approaches, exact |
| S2 | Isolated junction, saturated approach, fixed-time plan: discharge during green | within ±5% of the saturation flow (1,800 veh/h) |
| S3 | Switching honours the minimum green and intergreen | every recorded green and all-red lasts at least its minimum, less one UXsim step |
| S4 | Isolated junction, undersaturated fixed-time plan: total delay against Webster's uniform delay (continuous, deterministic) | within ±10% |
| T1 | Route allocator: per incoming link, platoons sent to each outgoing link | within one platoon of share x total |
| T2 | City grid at low demand (free flow): each link's whole-run count against UNsim | within ±3% |
| V1 | 100 km/h link with a 60 km/h limit: crossing time | within one step of L / 60 km/h |
| V2 | Discharge from a queue under the limit | within ±3% of c(60) |
| V3 | Lifting the limit restores the free-flow crossing | within one step |

**Cross-engine (reported; E2's ±15% TTS as the expectation, not a pass
condition):**
- `signal_isolated` under a Webster fixed-time plan;
- `signal_grid_2x2` under fixed-time and MP1;
- `signal_city_grid` under Webster fixed-time and MP1;
- E1 normal with an 80 km/h limit on the scenario's `speed_lane_drop`
  lever (M5 from 1,000 to 2,500 m and M6 from 0 to 500 m), both engines
  without the drop. (Corrected before any run: the first draft said "the
  five links before the lane drop"; the lever is the one the scenario
  defines.)

**Speed note:** signal scenarios step UXsim one step at a time from Python.
In C++ mode each call also syncs vehicle states, so their timing is reported
separately, not as the engine's speed.

## 4. Choices that need no decision but are recorded

- `deltan = 5` (UXsim's default). `deltan = 1` is run once on E1 as a
  sensitivity check, because platoons of 5 coarsen meters and closures.
- `random_seed = 0`. UXsim's DUO noise is off, so runs should be
  deterministic. U6 and U9 check this.

## 5. Results (2 Dec 2026)

Code: [`ripple_lab/engine_uxsim.py`](../ripple_lab/engine_uxsim.py), tests:
[`tests/test_engine_uxsim.py`](../tests/test_engine_uxsim.py), experiment:
[`experiments/uxsim_adapter.py`](../experiments/uxsim_adapter.py), results:
[`results/uxsim_adapter/`](../results/uxsim_adapter/).

### 5.1 Known answers

| # | Result |
|---|---|
| U1 | **Pass**, both modes. Node and piece conservation is exact at every step. Every platoon is created exactly once. Generated = finished + left at the horizon |
| U2 | **Pass**, both modes (free-flow crossing within one step of 72 s) |
| U3 | **Pass**. On E1, τ = 1.56 s per lane, set by the 3-lane freeway class (100 km/h, 2,000 veh/h, 150 veh/km). The other link classes (ramps and off-ramps) are capped |
| U4 | **Pass**, both modes (3 → 2 lane drop discharges within ±3% of 4,000 veh/h) |
| U5 | **Pass**, both modes (a link capped at 1,500 veh/h/lane discharges within ±3% of 3,000) |
| U6 | **Pass**, both modes (60 s chunks give identical cumulative counts) |
| U7 | **Not met**, both modes. F1's off-ramp flow over minutes 20–50 is +4.9% above 0.12 x upstream; F2 is −0.4% and F3 +2.3%. One 5-vehicle platoon in a 30 min window is 10 veh/h, 5.5% of a ~180 veh/h off-ramp flow, so the declared window is too short for platoon counts. Kept in the suite as an expected failure |
| U7b | Added **after** U7 missed (disclosed): whole-run counts. **Pass**, both modes: +0.3%, −1.2%, −2.6% |
| U8 | **Pass** (stage 1): capacity drop, signals, general turning fractions, logit route choice and a controller setting a speed limit were refused. Stage 2 accepts signals, turning fractions and speed limits; U8 now checks the capacity drop and logit refusals |
| U9 | **Pass**: E1 total time spent, Python 3,524.0 against C++ 3,525.3 veh-h (0.04%) |

**Two bugs found and fixed before the results above.** Both are in our code;
neither was tuning.
1. UXsim's `adddemand` restarts its platoon count in every demand window. On
   E1's 10 s steps of a time-varying profile, that lost up to 25% of the
   demand. The adapter now places one platoon each time an origin–destination
   pair's cumulative demand passes a multiple of `deltan`.
2. The origin-queue count was wrong at nodes that are both an origin and a
   destination (the corners of the synthetic grids). It now subtracts trips
   that end there.

  In C++ mode such a node can show a one-platoon (5 vehicle) negative
  queue for one step, from step alignment; the metric clips it at zero.

### 5.2 UXsim against UNsim (no capacity drop in either engine)

| Case | TTS UNsim | TTS UXsim | Δ TTS | Discharge UNsim | Discharge UXsim | Δ |
|---|---|---|---|---|---|---|
| E1 normal (M8, min 60–150) | 3,483.9 | 3,525.3 | +1.2% | 4,000 | 3,995 | −0.1% |
| E1 incident (M3, min 50–75) | 5,875.5 | 5,811.5 | −1.1% | 2,000 | 1,995 | −0.2% |
| two_routes (b1, min 30–150) | 726.4 | 567.3 | **−21.9%** | 1,800 | 1,353 | **−24.8%** |
| daganzo_spillback (b1) | 4,446.8 | 4,449.2 | +0.1% | 1,800 | 1,800 | 0.0% |
| braess_dynamic (A1-A + B1-E) | 716.9 | 861.7 | **+20.2%** | 2,708 | 2,696 | −0.4% |

TTS in veh-h; discharge in veh/h.

- **Where there is no route choice to make, the engines agree within about
  1%.** That covers E1 normal and incident, and Daganzo's spillback, where
  route 2 is never worth taking.
- **They disagree by about 20% on the two networks with a real route
  choice.** Both miss E2's TTS tolerance (±15%).
  - On `two_routes`, UNsim keeps route 1 at its bottleneck's capacity:
    1,800 veh/h, with a queue of about 160 vehicles on a1. UXsim splits
    about evenly: 1,358 and 1,340 veh/h, with no standing queue on route 1.
  - On `braess_dynamic`, UXsim sends more to route B (1,170 against
    1,057 veh/h) and holds more vehicles on S-A1 (81 against 56).
  - So the gap is in reactive route choice, not in link or node physics.
    This is the same class of difference E2 found between UNsim and SUMO on
    route-choice networks, and the item deferred to Phase 3 (aligning
    route-choice dynamics).
  - A candidate cause to test then, not now: UXsim updates every vehicle's
    route preference at once (weight 1.0 was declared), which can make
    routes flip together at each 60 s update.
- **`deltan` sensitivity (E1 normal):** `deltan = 1` gives 3,499.0 veh-h,
  −0.7% from `deltan = 5`, and +0.4% from UNsim.
- **For T4 in E3:** the UNsim–UXsim gap is small on link and node physics
  and about 20% on route choice. The yardstick will be large wherever route
  choice is active. The E3 write-up should report T4 separately for
  scenarios with and without active route choice.

### 5.3 Speed: Python against C++ mode

Setup:
- this laptop, 24 logical cores;
- median of 5 runs after one warm-up;
- wall-clock of `exec_simulation` only (world building excluded);
- full horizons: demand plus 2 h.

The grids are the declared synthetic grids: two-way, one lane, 0.5 km
spacing, DUO every 300 s, 500 veh/h from each edge node to the opposite edge
for 60 min, with no vehicles left at the horizon.

| Network | Links | Steps | Platoons | Python | C++, 1 thread | C++, all threads | Python / C++ |
|---|---|---|---|---|---|---|---|
| E1 normal | 14 | 2,769 | 4,196 | 5.03 s | 0.052 s | 0.150 s | **97x** |
| braess_dynamic | 7 | 1,840 | 1,351 | 0.74 s | 0.012 s | 0.057 s | **63x** |
| grid 5x5 | 80 | 1,421 | 1,000 | 0.43 s | 0.012 s | 0.051 s | **35x** |
| grid 10x10 | 360 | 1,421 | 2,000 | 1.72 s | 0.057 s | 0.078 s | **30x** |

- **The C++ engine is 30–97x faster than Python mode** on these networks.
  - The README's "about 30x" sits at the low end, on the largest grid.
  - The ratio is largest on E1, which is a long horizon with many platoons
    on few links.
- **Threads do not help at this size.** `threads=-1` is slower than one
  thread on every network here, by 1.4–4.9x. The fair parallel baseline for
  the exit is one single-threaded C++ run per core, as the approved protocol
  says.
- **Earlier exploratory runs, not in the record:** while building, single
  Python-mode runs of E1 took 25–30 s. Those used the earlier demand
  construction (bug 1 above), which also generated less demand. With the
  fixed construction the measured median is 5.0 s. The figure reported to
  the project lead mid-build ("about 0.054 s against 30 s") overstated the
  ratio, and is superseded by this table.
- **What it means for exit test 2:**
  - Against C++ UXsim, a 10x10 grid over a 2-hour horizon costs about 0.057 s
    per run on one core. The surrogate must reach 100x UXsim's throughput
    when UXsim runs one such process per core. That throughput will be
    measured under the E3 protocol, not extrapolated here.
  - For context only (a different measurement): S1 found UNsim's JAX forward
    pass on E1 took about 0.01 s, against 0.052 s for UXsim C++ here.

![UXsim adapter](../results/uxsim_adapter/fig_uxsim_adapter.png)

### 5.4 Stage 2 results (2 Dec 2026)

**Known answers** (both modes give identical values):

| # | Result |
|---|---|
| S1 | **Pass**: no outflow from an approach in any step its stage is not green, exactly; an approach held red all run discharges nothing |
| S2 | **Pass**, near the edge: 1,887 veh/h during green, +4.8% against ±5% of 1,800 |
| S3 | **Pass**: shortest green and all-red both 4.56 s (3 steps of 1.52 s) against minima of 5 s, under a controller asking to switch every second |
| S4 | **Pass**, near the edge: west approach 12.35 s against Webster's 11.25 s (+9.8%), south 15.50 s against 16.00 s (−3.1%) |
| T1 | **Pass**: the allocator's counts are within one platoon of share × total; the run's exit counts too |
| T2 | **Pass**: all 48 links of the 3x3 city grid (signals removed) within 0.93% of UNsim's whole-run counts |
| V1 | **Pass**: 118.6 s against 120 s (one step 1.56 s) |
| V2 | **Pass**: 3,673.1 against c(60) = 3,673.5 veh/h |
| V3 | **Pass**: 71.8 s against 72 s after the limit is lifted |

S2 and S4 near the edge both have the same source: the stop line can
discharge a queue above saturation flow (below).

**Three bugs found while building, all fixed before the results above:**
1. **UXsim's C++ wrapper (1.15.1) can stop advancing.** It passes the last
   step to the engine as a time, `end_ts × DELTAT`, which the engine floors
   back to a step. Float rounding can give `end_ts − 1` (step 31 at
   `DELTAT` = 1.52 s); then nothing runs and the world stays at that step.
   Stepping one step at a time hit this at once: no vehicle crossed a
   signal in C++ mode. The adapter now calls the C++ loop with the end half
   a step later and checks that the step advanced. Stage 1's results are
   unchanged on rerun (5.2 is identical to the digit), because its runs
   advanced in few, long calls.
2. **Lane closures were dropped by the stage 2 rewrite.** Change times are
   now rounded to UXsim steps, and the closure was read at the step's
   start, a fraction of a second before the closure began. It is now read
   mid-step. The rerun of 5.2 caught it (E1 incident came out equal to E1
   normal); a regression test was added (not declared in advance).
3. A green record of zero signals failed to build on networks without
   signals (a crash, not a wrong number).

**Cross-engine** (C++ mode; UNsim on its Python path at 1 s; no capacity
drop; TTS in veh-h):

| Case | UNsim | UXsim | Δ | Capped approaches (sensitivity) |
|---|---|---|---|---|
| `signal_isolated`, Webster fixed-time, 60 s | 10.5 | 10.5 | −0.5% | +0.1% |
| `signal_grid_2x2`, FT1 | 809.5 | 703.4 | −13.1% | +30.2% |
| `signal_grid_2x2`, MP1 | 154.7 | 152.1 | −1.7% | +13.1% |
| `signal_city_grid`, Webster fixed-time, 90 s | 565.4 | 521.6 | −7.8% | +65.4% |
| `signal_city_grid`, MP1 | 676.0 | 549.3 | **−18.7%** | +13.3% |
| E1 normal, 80 km/h on `speed_lane_drop` | 3,557.6 (incl. 73.8 limit delay) | 3,601.4 | +1.2% | – |

E1 with the limit: discharge at M8 4,000 against 3,998 veh/h.

- **Speed limits and turning fractions agree.** E1 with the limit is +1.2%,
  the same gap as without it. Free-flow turning counts agree within 1%.
- **An undersaturated signal agrees** (isolated junction, −0.5%).
- **Oversaturated signal networks do not agree well, and the gap depends on
  how UXsim's stop line is set up.**
  - As declared (green restores the piece's base outflow cap, which for an
    uncapped piece is UXsim's default of twice its capacity), UXsim serves
    queues faster. TTS is 2–19% lower, almost all of it in origin queues;
    vehicles on the road agree within 2–4%.
  - The reason: UXsim does not make a vehicle follow one that has just
    crossed into the next link, so a stop line discharges up to one vehicle
    per step. Only the outflow cap holds it to saturation flow.
  - **Post hoc, disclosed:** capping the approaches at their capacity while
    green (and letting the first vehicle go at the green's first step) gives
    S2 −1.8% (1,767 veh/h). But S4 then fails: +19% west, +2.6% south. And
    the grids swing to +13% to +65%.
  - Measuring S4's delay the same way on a free exit link gives −2.0 s, not
    zero. So S4's measurement has a step-alignment bias of about one step,
    and neither variant's S4 is sharp evidence.
  - Neither setting was tuned to match UNsim. The declared one is kept as
    the default; the capped one is `cap_signal_approaches=True`, and both
    are in `compare_stage2.json`.
- **What it means for E3:** on oversaturated signal networks, the UXsim
  yardstick carries a converter uncertainty of the order of 20% or more in
  TTS (−19% to +65% across the two settings). That is the same order as the
  route-choice gap in 5.2. T4 should be reported separately for signalised,
  oversaturated scenarios, or those scenarios left out of the UXsim
  yardstick.
- **Speed:** signal runs step UXsim from Python every 1.52 s step, with
  observation and control every second. That takes 16–37 s per run here,
  against 1.5–3.8 s for UNsim's Python path. This is the adapter's loop, not
  UXsim's engine speed, and is not used as the speed reference.

### 5.5 Status of the row

**Stage 1 and stage 2 are done:**
- links, pieces, ramps and the diagram match;
- fixed splits (diverges) and DUO;
- lane closures and ramp meters;
- signals (the same state machine as UNsim), speed limits (a real change of
  free speed) and general turning fractions (an enforced route per platoon);
- controllers in the loop, seeing the same observation as on UNsim;
- the same metrics as the UNsim engine;
- both modes.

**Open, recorded, not blocking the row:**
- U7 (platoon granularity);
- the stop-line discharge question above, for oversaturated signal
  networks. A fix would need UXsim's node model, not the converter. It is
  recorded for E3's yardstick.
