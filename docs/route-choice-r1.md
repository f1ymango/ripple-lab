# R1: dynamic route choice in the UNsim engine

**Date:** 30 Nov 2026. **Phase 1, layer L0**, checklist row "Dynamic route
choice from scenario files". **Why:** the ripple map's *adapted* mode
(roadmap section 4, L3) needs drivers who re-route, and E2 needs route choice
that can be matched against SUMO's.

## What UNsim offers (0.16.0, read from its source)

`World(route_choice=...)` takes `"fix"` (one commodity, diverge ratios given),
`"aon"` (all-or-nothing on free-flow times), `"duo"`, `"duo_multipoint"` and
`"duo_logit"` (temperature `logit_temperature`, default 60 s).

DUO (dynamic user optimum) is **reactive**: every route-update interval
(default 300 s) it computes shortest-path trees to every destination from
*instantaneous* link times and sends each destination's flow along them. Node
splits follow the destination make-up of each link's departing cohort (FIFO,
`node_fifo="strict"`). Tolls add to the cost. There is no iterated dynamic user
equilibrium (DUE). `unsim_diff.simulate_duo` runs the same model under
`jax.lax.scan`; with `duo_logit` the routing is a softmax, so gradients flow
through route choice, and `route_bias` is a differentiable parameter.

The instantaneous link time comes from one of two estimators:

- `avg_density` (used by `"duo"` and `"duo_logit"`): the link's average
  density, through the fundamental diagram, gives one speed for the link.
- `multipoint` (`"duo_multipoint"`): the same on ten equal segments, summed.

**Pitfall found reading the code:** in pure-Python mode each
`exec_simulation(duration_t=...)` call starts with no route trees and
recomputes them. Stepping one time step at a time (as our adapter does to let
controllers act) would therefore re-route every step, not every interval. The
adapter keeps the trees between calls (see below).

## Literature: what has a known answer

- **Two routes, one bottleneck, constant demand** (point-queue analysis, as in
  the bottleneck model): with demand *q* above the fast route's capacity
  *c₁*, route 1 discharges *c₁*, route 2 carries *q − c₁*, and route 1's queue
  delay equals the free-flow difference *t₂ − t₁*.
- **Daganzo (1998)**, *Queue spillovers in transportation networks with a route
  choice*, Transportation Science 32(1): if the bottleneck is so close to the
  diverge that the equalising queue cannot fit on its link, the queue spills
  back past the diverge and drivers behave as if the alternative did not
  exist. Dynamic loading with spillback is what makes this happen.
- **Dynamic Braess.** Arnott, de Palma and Lindsey (1993), Transportation
  Science 27(2): adding upstream bottleneck capacity can raise total cost.
  Akamatsu (2000, TR-B 34) and Akamatsu and Heydecker (2003, Transportation
  Science 37(2)) give a dynamic capacity paradox and a necessary and
  sufficient condition for it in saturated networks with queues. Our
  `braess.json` uses static BPR costs; in an LTM a link's travel time below
  capacity does not depend on flow, so a dynamic Braess case needs bottlenecks
  instead (`braess_dynamic.json`).
- **SUMO counterpart (for E2):** UNsim DUO corresponds to SUMO's
  `device.rerouting` (periodic rerouting on smoothed edge times); SUMO's
  iterative DUA gives a DUE, which UNsim does not have.

## Known answers, declared before running

All derived by hand from the triangular diagram (100 km/h, 1,800 veh/h/lane,
150 veh/km/lane) and the estimator definitions, in
[`ripple_lab/known_answers.py`](../ripple_lab/known_answers.py). DUO
equalises *estimated* route times, so the equilibrium queue depends on the
estimator; the real time drivers spend follows from the same queue.

**T1, two routes** ([`scenarios/two_routes.json`](../scenarios/two_routes.json)).
Route 1: a1 (3 km, 2 lanes) then b1 (1 km, 1 lane, the bottleneck), free 144 s.
Route 2: a2 (5 km) and b2 (1 km), 2 lanes, free 216 s. Demand 2,700 veh/h.

| | Point queue | `avg_density` | `multipoint` |
|---|---:|---:|---:|
| Route 2 flow (veh/h) | 900 | 900 | 900 |
| Vehicles on a1 | 90 | 166.7 | 94.6 |
| Real delay on route 1 (s) | 72 | 225.3 | 81.2 |
| Route 1 minus route 2, real (s) | 0 | +153.3 | +9.2 |

The `avg_density` estimator sees free flow until the link's *average* density
passes critical, so a queue filling part of a long link is invisible to it
for a while: drivers keep choosing route 1 until its real delay is three times
the equalising one.

**T2, Daganzo spillback** (variant `short` of T1: a1 is 0.3 km). The longest
queue a1 can hold costs 90 s, less than the 169 s by which route 2 is slower,
so route 2 is never shorter: it stays empty, b1 discharges 1,800 veh/h, and
the queue grows upstream of the diverge at 900 veh/h. Same for both
estimators (a full link has one density).

**T3, dynamic Braess** ([`scenarios/braess_dynamic.json`](../scenarios/braess_dynamic.json)).
Routes S→A→E and S→B→E, each 2.5 km of bottleneck section (2 km, 2 lanes, then
0.5 km at 1 lane) and 6 km of open road; variant `bridge` adds A→B (0.5 km).
Demand 2,700 veh/h, each bottleneck 1,800.

| | Point queue | `avg_density` | `multipoint` |
|---|---:|---:|---:|
| No bridge: travel time (s) | 306 | 306 | 306 |
| Bridge: flow on the bridge (veh/h) | 900 | 900 | 900 |
| Bridge: mean real travel time (s) | 414 | 580.8 | 422.2 |

Without the bridge nobody queues. With it, both bottlenecks saturate and
queues of 108 s (point queue) make all three routes equal: the bridge costs
every driver +108 s (+35%). With routes held fixed (fixed splits from the
no-bridge case, nobody on the bridge), the bridge changes nothing: the
*instant* effect is zero and the *adapted* effect is the paradox, as in E0.

**T4, consistency.** One-path network: `fixed_splits` and DUO give the same
counts. Python DUO stepped one step at a time equals one uninterrupted run.
Python and JAX DUO agree on T3.

### Tolerances (declared 30 Nov 2026, before the first run)

Route-update interval 60 s, demand constant from 0 to 150 min, measurement
window 90–150 min (means over the window; travel time by Little's law,
vehicles in the system over throughput).

| Test | Quantity | Pass if |
|---|---|---|
| T1 | route 2 flow | 900 ± 5% |
| T1 | vehicles on a1, `avg_density` / `multipoint` | 166.7 ± 15% / 94.6 ± 20% |
| T2 | vehicles entering route 2 | < 1 over the whole run |
| T2 | b1 discharge; growth of the queue upstream | 1,800 ± 1%; 900 ± 5% veh/h |
| T3 | bridge flow | 900 ± 10% |
| T3 | mean travel time with bridge, `avg_density` / `multipoint` | 580.8 ± 15% / 422.2 ± 10% |
| T3 | mean travel time without bridge | 306 s, within −1% / +10% |
| T3 | paradox sign | bridge > no bridge, both estimators |
| T3 | instant effect (routes fixed) | 0 within 10⁻⁹ relative |
| T4 | fix vs DUO on one path; stepped vs whole run | equal within 10⁻⁹ relative |
| T4 | Python vs JAX DUO on T3 | total time spent within 10⁻⁶ relative |

The 60 s interval is a choice for the tests: hard DUO sends a whole period's
flow down one route, and with 300 s the queue on a1 can drain completely in a
period (150 vehicles at 1,800 veh/h), which would shift the split. The
experiment shows the effect of the interval.

### Correction made before scoring T3

The T3 numbers above leave out the 1 km entry link `in` (36 s), which every
trip crosses whatever its route. Found when the first fixed-route run gave
342 s rather than 306 s. `known_answers.braess` now includes it: 342 s without
the bridge, 450 s with it (point queue), 616.8 s (`avg_density`) and 458.2 s
(`multipoint`). The tolerances are unchanged. T1 and T2 do not involve
trip times and are unaffected.

## How the adapter does it

- `behaviour.model = "dynamic_user_optimum"` (spec v0.1, see
  [scenario-spec.md](scenario-spec.md#behaviour)): `update_interval_s`
  (default 300), `travel_time` (`average_density` or `multipoint`), optional
  `logit_temperature_s` (logit routing on `average_density` times). Every
  demand row needs a destination; fixed splits are refused.
- `Engine.run()` uses UNsim's pure-Python DUO loop with the route trees kept
  across steps (`_keep_route_trees`), so lane closures and meter rates still
  act step by step. Without that, stepping one step at a time moves 54
  vehicles on T3 compared with one uninterrupted run; with it the two are
  identical.
- `Engine.simulate_jax()` runs UNsim's `simulate_duo` (no lane closures yet).
- Refused, with a message, rather than quietly simplified: capacity drop
  (`drop="ltm"` or `"ctm"`) or ramp storage with route choice, the JAX meter
  model (`Engine.jax()`) with route choice, lane closures in
  `simulate_jax()`, and `user_equilibrium` (UNsim has no DUE).

## Results

Code: [`experiments/r1_route_choice.py`](../experiments/r1_route_choice.py)
(about 1 minute), tests in
[`tests/test_route_choice.py`](../tests/test_route_choice.py). Output:
[`results/r1/`](../results/r1/). Window 90–150 min, update interval 60 s.

| Test | Quantity | Known answer | Engine | Declared range | |
|---|---|---:|---:|---|---|
| T1 `avg_density` | route 2 flow (veh/h) | 900 | 900.0 | ±5% | pass |
| T1 `avg_density` | vehicles on a1 | 166.7 | 163.5 | ±15% | pass |
| T1 `multipoint` | route 2 flow (veh/h) | 900 | 945.0 | ±5% | pass, at the edge |
| T1 `multipoint` | vehicles on a1 | 94.6 | 86.0 | ±20% | pass |
| T2 | vehicles entering route 2 | 0 | 0.0 | < 1 | pass |
| T2 | b1 discharge (veh/h) | 1,800 | 1,800.0 | ±1% | pass |
| T2 | queue growth upstream (veh/h) | 900 | 900.0 | ±5% | pass |
| T3 `avg_density` | bridge flow (veh/h) | 900 | 900.0 | ±10% | pass |
| T3 `avg_density` | travel time with bridge (s) | 616.8 | 609.5 | ±15% | pass |
| T3 `multipoint` | bridge flow (veh/h) | 900 | 900.0 | ±10% | pass |
| T3 `multipoint` | travel time with bridge (s) | 458.2 | 482.8 | ±10% | pass |
| T3 fixed routes | travel time without bridge (s) | 342 | 342.0 | −1% / +10% | pass |
| T3 `multipoint` | travel time without bridge (s) | 342 | 369.6 | −1% / +10% | pass |
| T3 `avg_density` | travel time without bridge (s) | 342 | 384.7 | −1% / +10% | **miss (+12.5%)** |
| T3 | paradox sign, `avg_density` / `multipoint` (s) | > 0 | +224.7 / +113.2 | > 0 | pass |
| T3 | instant effect of the bridge (veh-h) | 0 | −1·10⁻¹³ | 10⁻⁹ rel. | pass |
| T4 | stepped vs whole run (veh) | 0 | 0 | 10⁻⁹ rel. | pass |
| T4 | Python vs JAX, total time spent | 0 | 1.5·10⁻¹⁴ rel. | 10⁻⁶ | pass |

![T1 and T2](../results/r1/fig_r1_two_routes.png)
![T3](../results/r1/fig_r1_braess.png)
![sensitivity](../results/r1/fig_r1_sensitivity.png)

## Findings

1. **The engine reproduces the known answers.** Flow splits are exact
   (900.0 veh/h on T1 and on the T3 bridge), the Daganzo spillback case
   behaves as the theory says (route 2 never used, queue upstream growing at
   exactly 900 veh/h), and Python and JAX agree to 10⁻¹⁴.
2. **The dynamic Braess paradox appears, and only once drivers adapt.** With
   routes held fixed the bridge changes nothing (instant effect 0); with DUO it
   adds 113 s (`multipoint`) or 225 s (`avg_density`) to every trip, against
   108 s under point queues. This is E0's instant-versus-adapted logic, now on
   a dynamic engine with queues: the input the ripple map's adapted mode
   needs.
3. **The travel-time estimator decides how big the ripple is.** UNsim's
   default `avg_density` estimator does not see a queue filling part of a long
   link until the link's average density passes critical. Drivers keep
   choosing the queued route until its real delay is about three times the
   equalising one (T1: 163.5 vehicles on a1 against 94.6 with `multipoint` and
   90 for a point queue). On T3 it doubles the paradox. Ripple sizes measured
   with `avg_density` on long links would be inflated; `multipoint`, or
   shorter links (`physics.cell_length`), is closer to the real queue. For E2
   this is the first thing to align with SUMO, whose rerouting uses measured
   edge speeds.
4. **Hard DUO oscillates, and the oscillation has a cost.** Each update
   period sends a whole OD's flow down one route (the per-minute flow in the
   first figure switches between 0 and 2,700 veh/h). Time averages are still
   right, but on the symmetric no-bridge network the switching overloads one
   bottleneck after the other: +12.5% travel time with `avg_density` (the one
   declared tolerance missed), +8% with `multipoint`, growing to +21% with a
   300 s interval. Logit routing removes it: with a 15 or 60 s temperature the
   no-bridge case gives exactly 342 s and T1's split stays at 900 veh/h. A
   240 s temperature spreads drivers onto the slower route regardless of
   cost (1,149 veh/h on route 2): logit is a stochastic equilibrium, not
   Wardrop's.
5. With a 300 s interval (UNsim's default) the T1 queue empties within some
   periods; the split stays at 900 veh/h but the queue averages 128 vehicles
   instead of 164.

## Not done, and what comes next

*Update 30 Nov 2026: the first two items are done in R2
([route-choice-r2.md](route-choice-r2.md)).*

- **Capacity drop with route choice (R2).** Our drop lives in a
  single-commodity JAX step; DUO needs the per-destination step. Until then
  the E1 corridor stays on fixed splits, and drop or storage with route
  choice is refused.
- **Per-step levers in the JAX DUO model** (closures, meters, gradients
  through them): same work as R2.
- **Partial compliance** (a share of drivers re-routing): UNsim sets the mode
  for the whole world; belongs with the ripple map row.
- **DUE**: only if E2 compares with SUMO's iterative assignment.
- **E2**: with route choice in place, the next Phase 1 core step. Declare the
  estimator and the interval on both sides (SUMO `device.rerouting` period
  and adaptation) before comparing.

## Sources

- Seo, T. (2026). End-to-end differentiable network traffic simulation with
  dynamic route choice. [arXiv 2604.11380](https://arxiv.org/abs/2604.11380);
  UNsim 0.16.0 source (`World._exec_duo`, `unsim_diff.simulate_duo`).
- Daganzo, C. F. (1998). Queue spillovers in transportation networks with a
  route choice. *Transportation Science* 32(1), 3–11.
  [record](https://its.berkeley.edu/node/4751).
- Arnott, R., de Palma, A., Lindsey, R. (1993). Properties of dynamic traffic
  equilibrium involving bottlenecks, including a paradox and metering.
  *Transportation Science* 27(2), 148–160.
  [doi:10.1287/trsc.27.2.148](https://pubsonline.informs.org/doi/fpi/10.1287/trsc.27.2.148).
- Akamatsu, T. (2000). A dynamic traffic equilibrium assignment paradox.
  *TR-B* 34(6), 515–531.
  [record](https://ideas.repec.org/a/eee/transb/v34y2000i6p515-531.html).
- Akamatsu, T., Heydecker, B. (2003). Detecting dynamic traffic assignment
  capacity paradoxes in saturated networks. *Transportation Science* 37(2),
  123–138. [doi:10.1287/trsc.37.2.123.15245](https://pubsonline.informs.org/doi/10.1287/trsc.37.2.123.15245).
- Boyles, S. D., Lownes, N. E., Unnikrishnan, A. *Transportation Network
  Analysis*, vol. I (dynamic assignment chapters).
  [arXiv 2502.05182](https://arxiv.org/pdf/2502.05182).
- SUMO documentation, Automatic Routing (`device.rerouting`).
  [sumo.dlr.de](https://sumo.dlr.de/wiki/Demand/Automatic_Routing).
