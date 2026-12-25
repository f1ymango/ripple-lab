# Ripple Lab research log

The experiments behind Ripple Lab, in the order they were run, with the
tracker and the dated update log. Each section links its write-up, script
and results. Tolerances and directions were declared before each run; tests
that were not met are kept and reported as found.

Current phase and next steps: [`COMPASS.md`](../COMPASS.md). Scope and
roadmap: [`roadmap.md`](roadmap.md).

## Reproducing the experiments

From the repository root, after installing with the `dev` and `env` extras
(see the [README](../README.md#install)):

```bash
python -m pytest
python -m experiments.e0_braess
python -m experiments.e1_metering
python -m experiments.e1b_mainstream   # ~10 minutes: four LP solves
python -m experiments.p0_scenarios     # draws the scenario files
python -m experiments.s1_unsim_spike   # about 1 minute on a laptop CPU
python -m experiments.s2_ltm_capacity_drop   # about 2 minutes
python -m experiments.s3_metering_with_drop   # about 20 minutes
python -m experiments.s4_closed_loop_metering   # about 40 minutes (needs results/s3/)
python -m experiments.s5_metering_with_storage   # about an hour (needs results/s4/)
python -m experiments.r1_route_choice   # about 1 minute
python -m experiments.r2_route_choice_drop   # about 5 minutes
python -m experiments.e2_engine_agreement   # about 40 minutes on 12 processes; needs SUMO (SUMO_HOME)
python -m experiments.e2b_sumo_drop --screen            # about an hour (EIDM runs are slow); needs SUMO
python -m experiments.e2b_sumo_drop --group C --screen  # memory effect, about 1.5 hours (TraCI)
python -m experiments.e2b_sumo_drop --group C           # then the E1 rerun, several hours
python -m experiments.e2b_alinea_diagnosis   # about a minute (uses saved SUMO runs)
python -m experiments.benchmark_baselines   # a few minutes; benchmark leaderboard rows
python -m experiments.ripple_map_v1         # about 1.5 hours on 12 processes; needs SUMO
python -m experiments.ripple_map_v1_1       # about 3 hours on 12 processes; needs SUMO
python -m experiments.signals_baselines     # one process; about 13 minutes on a laptop
```

SUMO (tested with 1.27.1) is needed only for E2 and its tests, which skip
without it; install it from eclipse.dev/sumo and set `SUMO_HOME`.

UNsim is pinned because its API is young and the adapter uses a few of its
private names; upgrade it deliberately and rerun the tests.

Scenarios are JSON files in [`scenarios/`](../scenarios/) following the
[Ripple scenario specification](scenario-spec.md) (GMNS-based). New
experiments should load them with `ripple_lab.scenario` rather than hard-code
networks.

## E0: Braess detection

**Question:** can the ripple scan find Braess's paradox where we know it exists?
**Answer:** yes. Output: [`results/e0/e0_braess.json`](../results/e0/e0_braess.json),
from [`experiments/e0_braess.py`](../experiments/e0_braess.py).

The scan perturbs every link two ways: +10% capacity, and closure. For each, it
compares the effect with routes held fixed (*instant*) against the effect
after drivers re-equilibrate (*adapted*). It flags a lever when the two
disagree with the naive expectation.

On the four-node Braess network (4,000 trips, bridge cost 10·x/4000 minutes):

- Under user-equilibrium routing, the scan flags **only the bridge**, for both
  levers. Adding bridge capacity looks helpful with routes fixed (−2,525
  vehicle-minutes) but raises total travel time once drivers react (+2,083).
  Closing it lowers total travel time by 66,667 vehicle-minutes (−20.4%).
- Under system-optimal routing it flags nothing, as theory requires.
- A two-route control network flags nothing.

The demand sweep shows that the same road's verdict depends on how busy the
network is. With a free bridge, closing it raises total travel time by 150%
at 1,000 trips, lowers it by up to 25% between 3,000 and 9,000 trips, and
changes nothing above 9,000 (nobody uses the bridge). Those thresholds match
the hand calculation. The largest UE/SO ratio in the sweep is exactly 4/3,
which is the known bound for linear travel times.

![E0 closure effect](../results/e0/fig_e0_closure_effect.png)

**Limits:** static equilibrium on textbook networks. It shows that the scan's
logic is right. It does not test dynamics, queues, capacity drop or real data;
those are E1 onwards.

## E1: ramp-metering headroom (problems A and C)

**Question:** on a motorway peak, with and without an incident, how much delay
can feedback ramp metering save? **Output:** [`results/e1/`](../results/e1/)
from [`experiments/e1_metering.py`](../experiments/e1_metering.py). Open
[`e1_playback.html`](../results/e1/e1_playback.html) in a browser to watch
both runs side by side.

**Set-up** (fixed before the first run): a 12 km, 3-lane motorway narrowing to
2 lanes at km 10; three on-ramps (storage 120 vehicles each) and three
off-ramps; a 4-hour peak; and an incident case blocking two of three lanes at
km 4.5 for 30 minutes. The engine
([`corridor.py`](../ripple_lab/corridor.py)) is a cell transmission model with
capacity drop, first-in-first-out off-ramps, ramp queues and an origin queue,
all counted in delay. The controller is ALINEA
([`control.py`](../ripple_lab/control.py)) with queue override.

**Findings** (10% capacity drop unless stated):

1. **Local ALINEA saves little:** 4,532 → 4,335 vehicle-hours of delay on the
   normal peak (−4.4%) and 7,028 → 6,760 with the incident (−3.8%). Most of
   the motorway delay it removes reappears as ramp queues (834 and 1,031
   vehicle-hours).
2. **The saving depends on load.** Below the bottleneck's capacity the normal
   peak has no delay to save. The percentage saved peaks at about 4.4% when
   peak demand is 107–113% of capacity, then shrinks; the absolute saving
   keeps growing up to about 300 vehicle-hours.
3. **Breakdown is the expensive part.** Without any capacity drop, the same
   normal peak costs 1,728 vehicle-hours; with a 10% drop it costs 4,532
   (2.6×). If a controller could prevent breakdown entirely, the reference
   ceiling is about 63% less delay (44% with the incident). Local ramp
   metering cannot get there: three ramps cannot store the excess demand.
4. **Storage limits bind.** In the incident case one ramp queue reached 165
   vehicles against storage of 120, because the merge itself could not
   accept more ramp traffic. On a real network that queue would reach
   surface streets.

![E1 time-space](../results/e1/fig_e1_time_space.png)
![E1 capacity drop](../results/e1/fig_e1_capacity_drop.png)

More charts: [delay breakdown](../results/e1/fig_e1_delay_breakdown.png),
[demand sweep](../results/e1/fig_e1_demand_sweep.png).

**Limits:** one synthetic corridor; first-order (cell transmission) physics; no
driver re-routing; parameters are typical literature values, not calibrated.
The "ceiling" is a reference (the same run without a capacity drop), not a
proven optimum. Delay is very sensitive to the capacity drop, so measuring it
from real data matters.

**What it points to (E1b):** test controllers that can hold traffic upstream
without breakdown — variable speed limits as mainstream metering, and
coordinated metering across ramps — against an optimisation-based upper bound;
and estimate the capacity drop from NDW data.

## E1b: speed-limit control against the optimal bound

**Question:** can mainstream control with variable speed limits capture the
breakdown headroom E1 found? **Method borrowed from the literature** (see
[`docs/literature-e1b.md`](literature-e1b.md)):

- **Lower bound:** Gomes and Horowitz's relaxed cell transmission LP, without a
  capacity drop ([`lp_bound.py`](../ripple_lab/lp_bound.py)). No controller in our
  engine can do better; tests check this on small cases.
- **Speed limits:** a speed-limited application area upstream of each
  bottleneck with an acceleration area before it (Carlson et al., 2011), using
  our integral law on bottleneck *criticality*. Speed-limited capacity follows
  the triangular diagram (Hegyi/Han).

**Output:** [`results/e1b/`](../results/e1b/) from
[`experiments/e1b_mainstream.py`](../experiments/e1b_mainstream.py), with an
[animated playback](../results/e1b/e1b_playback.html) showing the speed-limit
signs. E1's corridor, demand and incident are unchanged.

| Delay (vehicle-hours) | Normal peak | Incident peak |
|---|---:|---:|
| No control | 4,532 | 7,028 |
| ALINEA ramp metering (E1) | 4,335 | 6,760 |
| Speed limits | 3,659 | 7,199 |
| Speed limits + ALINEA | 4,145 | 6,770 |
| Idealised limits + ALINEA | 3,175 | 5,992 |
| **Lower bound** (ramp storage respected) | **1,673** | **3,909** |
| Lower bound (unlimited ramp storage) | 1,591 | 3,581 |

Speed-limit gain 0.2. Practical limits: 20 km/h minimum, 10 km/h steps.
Idealised: 5 km/h minimum, 1 km/h steps.

**Findings:**

1. **The bound confirms E1's estimate.** About 63% of the normal-peak delay
   (44% with the incident) is avoidable in principle. E1's rough ceiling was
   1,677; the LP gives 1,673.
2. **Speed limits help, partly.** At the default gain the best practical
   result is −19% on the normal peak (speed limits alone), and nothing on the
   incident peak; the best practical run in the gain sweep is −22% (gain 0.1,
   with ALINEA). With idealised limits, speed limits plus ALINEA reach −30%
   and −15%.
3. **Practical restrictions matter.** With 10 km/h steps and a 20 km/h floor,
   results jump around as the gain changes (3,528–4,500 vehicle-hours). With
   fine steps they are steadier ([gain chart](../results/e1b/fig_e1b_gain.png)).
4. **The control law is the main gap.** The time-space chart shows the lane
   drop still breaking down under speed-limit control, with a second queue in
   the speed-limited area. The integral law reacts to breakdown rather than
   anticipating it.
5. **The bound is probably not achievable.** Its optimal plan keeps a
   standing queue at the bottleneck discharging at full capacity, which is
   only possible because the LP has no capacity drop. The achievable optimum
   lies between our best controller and the bound.

![E1b delay](../results/e1b/fig_e1b_delay.png)
![E1b time-space](../results/e1b/fig_e1b_time_space.png)

**Limits:** our controller implements the published structure, not the
published equations, which we have not read in full. One corridor; uncalibrated
parameters; no re-routing. Each LP solve takes a few minutes, and HiGHS
reported a numerical error on a truncated 2-hour test horizon (the full 6-hour
runs solved to optimality), so the bound's solver behaviour needs watching.

**Next (E1c, deferred to Phase 3), again literature-first:** a tighter bound from the
mixed-integer formulation with capacity drop
([arXiv 2106.10347](https://arxiv.org/pdf/2106.10347)); an anticipatory
controller (model-predictive control on the corridor model, after Hegyi and
Han); and HERO-style coordinated ramp metering.

## S1: engine spike (UNsim)

**Question:** should the Phase 1 network engine build on UNsim, an open,
differentiable link transmission model in JAX (Seo, 2026)? **Full write-up and
options:** [`docs/engine-spike-s1.md`](engine-spike-s1.md). **Output:**
[`results/s1/`](../results/s1/) from
[`experiments/s1_unsim_spike.py`](../experiments/s1_unsim_spike.py), with an
[animated playback](../results/s1/s1_playback.html) of both engines side by side.

| Delay (vehicle-hours) | Normal: CTM | Normal: UNsim | Incident: CTM | Incident: UNsim |
|---|---:|---:|---:|---:|
| No control, no capacity drop | 1,728 | 1,729 | 4,093 | 4,121 |
| ALINEA, no drop | 1,677 | 1,678 | 3,914 | 3,942 |
| No control, 10% drop (UNsim: our rule bolted on) | 4,532 | 4,686 | 7,028 | 7,080 |
| Optimal metering, no drop (CTM: LP bound; UNsim: gradient descent) | 1,591 | 1,592 | 3,581 | 3,639 |

**Findings:**

1. **The engines agree** within 0.1% (normal) and 0.7% (incident) without
   capacity drop, with or without ALINEA.
2. **Gradients are correct and fast:** they match finite differences; one
   forward and backward pass takes 0.05 s on a laptop CPU.
3. **Gradient descent reaches the optimal-control bound** (1,592 against
   1,591), but only after we borrowed Reilly et al.'s (2015) parametrisation:
   the meter as a *fraction* of what the ramp could send. As a *rate* in
   veh/h, a non-binding meter has zero gradient and the optimiser never
   moved. Lesson for every lever: parametrise it so it always acts.
4. **Capacity drop needs a proper LTM model.** Our CTM rule, bolted on,
   creates a ghost queue after the lane drop; van der Gun et al. (2017) give
   the LTM version (done in S2).

**Decision (29 Nov 2026):** build Phase 1 on UNsim (moving the lab from
PyTorch to JAX), behind one adapter
([`engine_unsim.py`](../ripple_lab/engine_unsim.py)), with our CTM kept as the
reference engine.

## S2: capacity drop in the LTM

**Question:** can a capacity drop built for the link transmission model replace
the bolted-on CTM rule? **Write-up:**
[`docs/ltm-capacity-drop-s2.md`](ltm-capacity-drop-s2.md). **Output:**
[`results/s2/`](../results/s2/) from
[`experiments/s2_ltm_capacity_drop.py`](../experiments/s2_ltm_capacity_drop.py),
with a [playback](../results/s2/s2_playback.html).

We implemented the node rules of van der Gun, Pel and van Arem (2017): a link
that cannot send its demand drops to its discharge rate until its exit queue
clears, and an overloaded link accepts at most its merging discharge rate.

| Delay (vehicle-hours), 10% drop | CTM | LTM + CTM rule | LTM + van der Gun |
|---|---:|---:|---:|
| Normal, no control | 4,532 | 4,686 | 4,704 |
| Normal, ALINEA | 4,335 | 4,482 | 4,497 |
| Incident, no control | 7,028 | 7,080 | 7,091 |
| Incident, ALINEA | 6,760 | 6,813 | 6,824 |

**Findings:**

1. **No ghost queue**: the piece after the lane drop stays at 20 veh/km/lane,
   as in the CTM.
2. **The remaining gap is the CTM's discretisation.** The LTM breaks down as
   soon as demand exceeds capacity; the CTM waits about five minutes for a
   cell to fill. As cells shrink from 0.5 to 0.125 km, the CTM's delay rises
   toward the LTM's (4,530 → 4,613; incident 7,002 → 7,098), while the LTM's
   stays at 4,700 and 7,092–7,094. E1's CTM delays with a drop are
   optimistic by up to 4%.
3. **Gradient metering with the drop settles about 10% below ALINEA** (normal
   ≈ 4,050 vs 4,497; incident ≈ 6,075 vs 6,824), and passes plans at 3,073
   that it cannot hold: breakdowns make total time spent jump, and the
   gradient does not see the jumps. Next: an optimiser that sees breakdowns
   (literature first).

## S3: metering with a capacity drop in the model

**Question:** can a search that sees breakdowns find and hold better meter
plans than gradient descent? **Write-up:**
[`docs/metering-with-drop-s3.md`](metering-with-drop-s3.md). **Output:**
[`results/s3/`](../results/s3/) from
[`experiments/s3_metering_with_drop.py`](../experiments/s3_metering_with_drop.py).

Literature first: with a drop, the optimal plan clears the bottleneck, then
holds it just below breakdown (Cao, Nilsson and Coogan, 2021; exact solution
is a mixed-integer program, too slow for E1); gradients are biased where the
objective jumps (Suh et al., 2022). So: CMA-ES on 10-minute plans, batched in
JAX, then a gradient polish on 1-minute plans.

| Delay (vehicle-hours), 10% drop | Normal | Incident |
|---|---:|---:|
| No control | 4,704 | 7,091 |
| ALINEA | 4,497 | 6,824 |
| Gradient descent (S2), best seen | 3,122 | 6,098 |
| CMA-ES + polish | **2,926** (−35% vs ALINEA) | **6,069** (−11%) |
| … under small plan perturbations (median) | 3,540 | 6,072 |
| Lower bound (no-drop optimum) | 1,592 | 3,634 |

**Findings:** the search sees breakdowns and finds plans with the predicted
shape (hold the last ramp to keep the lane drop just below breakdown); two
seeds agree within 1%. But open-loop plans near breakdown are fragile, so the
next step is feedback (ALINEA under the plan, or receding-horizon control).
With the incident, a breakdown is forced and gradients already do as well.

## S4: closed-loop metering under demand noise

**Question:** does closing the loop keep the optimised plans' gains when the
demand differs from the forecast? **Write-up:**
[`docs/closed-loop-metering-s4.md`](closed-loop-metering-s4.md).
**Output:** [`results/s4/`](../results/s4/) from
[`experiments/s4_closed_loop_metering.py`](../experiments/s4_closed_loop_metering.py).

Literature first: a hierarchy with ALINEA tracking an optimal plan
(Papamichail et al., 2010), and receding-horizon control that models the drop
(Cao et al., 2021). Controllers planned on nominal demand. The plant runs
nominal demand and 10 random realisations (level ±5%, 10-minute swings ±5%).

| Delay (vehicle-hours), median of 10 realisations | Normal | Incident |
|---|---:|---:|
| No control | 4,167 | 6,381 |
| ALINEA | 4,001 | 6,130 |
| S3 plan, open loop | 3,665 | 6,389 |
| Plan + density-tracking feedback | 3,855 | 5,902 |
| **MPC** (CMA-ES every 10 min, 2-h horizon) | **2,727** (−32%) | **5,543** (−10%) |

**Findings:** MPC beats ALINEA in every realisation and has the best worst
case. It also beats S3's plan on nominal demand (2,452 against 2,944). The
open-loop plan is unreliable, and tracking its densities does not fix it.
**Caveat:** the optimisers have no ramp-storage limit and hold up to about
1,500 vehicles on the ramps, while ALINEA keeps to 120 per ramp. The gain
over ALINEA is therefore not like for like until queue limits are in the
model, which is the next step.

## S5: metering with ramp storage kept

**Question:** with every controller held to 120 vehicles of storage per ramp,
what is left of the optimisers' gain over ALINEA? **Write-up:**
[`docs/metering-with-storage-s5.md`](metering-with-storage-s5.md).
**Output:** [`results/s5/`](../results/s5/) from
[`experiments/s5_metering_with_storage.py`](../experiments/s5_metering_with_storage.py).

The engine now enforces the scenario's ramp storage (`storage=True`): each
step a meter releases at least what keeps its ramp within storage (ALINEA's
queue override, applied to every controller). S3 and S4 rerun with it.

| Delay (vehicle-hours) | Normal | Incident |
|---|---:|---:|
| ALINEA, median of 10 realisations | 4,003 | 6,133 |
| MPC, median of 10 realisations | **3,590** (−10%) | 6,170 (+0.6%) |
| Best plan, nominal demand (S3 search with storage) | 4,114 (−9%) | 6,818 (−0.1%) |
| *Best plan, unlimited storage (S3)* | *2,926* | *6,069* |
| Lower bound (no drop), storage kept | 1,675 | 3,938 |

**Findings:** most of S3–S4's gain came from ramp storage real ramps lack.
With storage kept, MPC still beats ALINEA by about 10% on the normal peak
(9 of 10 realisations) and matches it with the incident. The headroom (the
bound) remains, but ramps alone cannot hold enough vehicles to reach it:
that needs other levers (speed limits, routing), which is the multi-lever
case for Phase 3. This closes the metering thread for Phase 1.

## R1: dynamic route choice

**Question:** does the UNsim engine, reading route choice from scenario
files, reproduce answers known from theory? **Write-up:**
[`docs/route-choice-r1.md`](route-choice-r1.md). **Output:**
[`results/r1/`](../results/r1/) from
[`experiments/r1_route_choice.py`](../experiments/r1_route_choice.py).

Scenarios with `behaviour.model = "dynamic_user_optimum"` now run on UNsim's
reactive route choice (DUO). Answers were derived by hand
([`known_answers.py`](../ripple_lab/known_answers.py)) and tolerances declared
before the first run; 18 of 19 checks pass.

| Test | Known answer | Engine |
|---|---:|---:|
| T1 two routes: flow on the slower route (veh/h) | 900 | 900.0 |
| T2 Daganzo spillback: vehicles on the alternative | 0 | 0 |
| T3 dynamic Braess, routes fixed: effect of the bridge | 0 | 0 |
| T3 with re-routing, travel time without / with bridge (s), `multipoint` | 342 / 458 | 370 / 483 |
| Python vs JAX, total time spent | equal | 1.5·10⁻¹⁴ relative |

![R1 Braess](../results/r1/fig_r1_braess.png)

**Findings:** the paradox appears only once drivers adapt, which is what the
ripple map's adapted mode needs. UNsim's default travel-time estimator
(`avg_density`) misses part-filled queues on long links and roughly doubles
the paradox; `multipoint` is close to the real queue. Hard DUO switches whole
flows between routes each update period, which costs up to 12.5% on a
symmetric network (the one missed tolerance); logit routing removes it.
Capacity drop with route choice followed in R2.

## R2: route choice with the capacity drop

**Question:** does route choice still give the known answers once
bottlenecks break down? **Write-up:**
[`docs/route-choice-r2.md`](route-choice-r2.md). **Output:**
[`results/r2/`](../results/r2/) from
[`experiments/r2_route_choice_drop.py`](../experiments/r2_route_choice_drop.py).

The LTM capacity drop of S2 now runs inside UNsim's per-destination DUO step,
with lane closures, meters and ramp storage (`run(drop="ltm")`). 11 of 14
declared checks pass; the three misses share one cause.

| Test (drop 10%) | Known answer | Engine |
|---|---:|---:|
| No drop vs UNsim's own DUO; one path vs S2's fixed-splits step | equal | within 4·10⁻¹⁵ |
| Two routes: bottleneck discharge / flow on route 2 (veh/h), `avg_density` | 1,620 / 1,080 | 1,620.0 / 1,080.0 |
| Braess: flow on the bridge (veh/h) | 540 | 540.0 |
| Braess with logit routing, no bridge (s) | 342 | 342.0 |

![R2 Braess](../results/r2/fig_r2_braess.png)

**Findings:** the drop makes the Braess paradox larger: with logit routing
the bridge costs +346 s per trip instead of +238 s, because it causes
breakdowns at both bottlenecks. The misses come from hard route switching
with the `multipoint` estimator, which drains the short queue so the
bottleneck idles (already visible in R1); the drop step itself matches S2
exactly. UNsim's Python and JAX DUO break exact route ties differently (2.7%
apart on the symmetric network).

## E2: does UNsim agree with SUMO?

**Question** (roadmap section 5): do the fast engines agree with SUMO enough
to search with? **Write-up:**
[`docs/e2-engine-agreement.md`](e2-engine-agreement.md). **Output:**
[`results/e2/`](../results/e2/) from
[`experiments/e2_engine_agreement.py`](../experiments/e2_engine_agreement.py),
with the new SUMO adapter [`engine_sumo.py`](../ripple_lab/engine_sumo.py).

SUMO was calibrated on its own lane-drop networks so its queue discharge
matches UNsim's (Krauss tau 1.34 and 1.42 s), then run on 10 seeds per case;
tolerances were declared before any run.

| Primary check | Result | |
|---|---|---|
| Ranking of 5 meter settings, E1 normal / incident | ρ = 0.9 / 1.0 | pass |
| Sign of every significant lever effect | 8 of 9 | fail: ALINEA, E1 normal |
| Braess paradox | both engines | pass |

![E2 effects](../results/e2/fig_e2_effects.png)

**Verdict (declared rule):** UNsim for screening only; SUMO in the loop.
**Why the flip:** UNsim's ALINEA gain comes from preventing a 10% capacity
drop; default SUMO shows about 1% at a lane drop, so it cannot verify levers
whose value is breakdown prevention. On the corridor the engines otherwise
agree (road time within 4%, bottleneck discharge within 0.5%); the
route-choice networks do not yet compare (SUMO's rerouting swings much
harder; lane-level merges lose capacity). Follow-up is the project lead's
choice: a capacity drop in SUMO (E2b), aligning route-choice dynamics, or
accepting the verdict.

**E2b: a capacity drop in SUMO** ([write-up](e2b-sumo-capacity-drop.md),
[`results/e2b/`](../results/e2b/) from
[`experiments/e2b_sumo_drop.py`](../experiments/e2b_sumo_drop.py)). Fourteen
vehicle-type settings from the literature (EIDM drive-off and reaction time;
Krauss with a reaction delay and weaker low-speed acceleration) were screened
on the two lane-drop roads against rules declared first: discharge 1,800
±5%, drop 5-20%, persistent, safe, on both roads. **None qualifies.** EIDM
drops 9-19% where two lanes become one but only 1-5% where three become two
(E1's case); Krauss with a 1.0 s reaction delay drops 13% on 3→2 but cannot
reach 1,800 veh/h on one lane. So the E1 rerun did not run, and the next
step is the project lead's choice.

![E2b drop by road](../results/e2b/fig_e2b_drop_by_road.png)

## Signals and literature baselines

**Question** (Phase 1 exit): are literature baselines reproduced in
direction, e.g. max-pressure ahead of fixed-time under congestion?
**Write-up:** [`docs/signals-literature-and-plan.md`](signals-literature-and-plan.md)
(literature, plan, directions declared before any run, results).
**Output:** [`results/signals/`](../results/signals/) from
[`experiments/signals_baselines.py`](../experiments/signals_baselines.py);
signals in [`signals.py`](../ripple_lab/signals.py) and the UNsim engine,
tests in [`tests/test_signals.py`](../tests/test_signals.py).

| Check | Result |
|---|---|
| Known answers K1-K8 (uniform delay, saturation discharge, spillback, both paths agree) | all pass |
| Kouvelas design, 2x2 grid: fixed-time carries only its own demand; MP stays below it; MP1 ≤ MP2 | pass (10 of 10 seeds) |
| MP stable on both demands | MP1 pass; MP2 oscillates (fail by the rule) |
| Actuated ahead of fixed-time at v/c ≤ 0.5 | pass |
| MP1 ahead of Webster fixed-time at moderate congestion, 3x3 grid | **fail**: −20%; ahead at high demand (+13%) |

**Decision (project lead, 2 Dec 2026):** closed with a narrower claim, the
Kouvelas design reproduced in direction; the city grid, MP2 and actuated near
saturation are reported as found
([decision](signals-literature-and-plan.md#decision-2-dec-2026)).

![2x2 grid](../results/signals/fig_signals_grid_2x2.png)

## Tracker

| Item | Status | Evidence |
|---|---|---|
| Scope, method, roadmap agreed | Done | [proposal](roadmap.md) |
| Lab package and environment | Done | this folder |
| E0 Braess detection | Passed | [results](../results/e0/e0_braess.json), [tests](../tests/test_ripple.py) |
| Data-anchor survey (first pass) | Done; checks open | [data-sources.md](data-sources.md) |
| Dynamic engine (cell transmission + capacity drop) | Done (corridor) | [corridor.py](../ripple_lab/corridor.py), [tests](../tests/test_corridor.py) |
| E1 ramp-metering headroom | Done: local ALINEA ≈ 4%; breakdown ceiling ≈ 44–63% | [results](../results/e1/), [playback](../results/e1/e1_playback.html) |
| E1b speed-limit control vs optimal bound | Done: best −19% practical, −30% idealised; bound −63% | [results](../results/e1b/), [literature](literature-e1b.md) |
| Scenario specification v0.1 (GMNS-based) | Done | [spec](scenario-spec.md), [scenarios](../scenarios/), [tests](../tests/test_scenario.py), [figure](../results/p0/fig_scenarios.png) |
| Tool and literature survey | Done | [tool-survey.md](tool-survey.md) |
| **Phase 0** | **Closed 29 Nov 2026** | exit test met: E0 passed; E1/E1b show ≈63% avoidable delay |
| Phase 1 first step: S1 engine spike (UNsim) | Done: matches CTM; gradient descent reaches the LP bound; drop missing | [write-up](engine-spike-s1.md), [results](../results/s1/), [tests](../tests/test_engine_unsim.py) |
| Phase 1 engine decision | Decided: build on UNsim (JAX) | [options](engine-spike-s1.md#options-for-the-phase-1-engine), [roadmap decision 6](roadmap.md#decisions-28-nov-2026) |
| UNsim adapter reading scenario files | Done | [engine_unsim.py](../ripple_lab/engine_unsim.py), [tests](../tests/test_engine_unsim.py) |
| S2: LTM capacity drop (van der Gun et al., 2017) | Done: no ghost queue; grid-independent; CTM gap explained | [write-up](ltm-capacity-drop-s2.md), [results](../results/s2/), [tests](../tests/test_engine_unsim.py) |
| S3: metering optimiser that sees breakdowns | Done: CMA-ES + polish −35% vs ALINEA (normal); plans fragile open-loop | [write-up](metering-with-drop-s3.md), [results](../results/s3/), [tests](../tests/test_engine_unsim.py) |
| S4: closed-loop metering under demand noise | Done: MPC −32% / −10% vs ALINEA (median); open loop and plan tracking unreliable; optimisers lack ramp-storage limits | [write-up](closed-loop-metering-s4.md), [results](../results/s4/), [tests](../tests/test_closed_loop.py) |
| S5: ramp-storage guardrail in the engine; S3/S4 rerun with it | Done: gain over ALINEA shrinks to −10% (normal) and none (incident); metering thread closed for Phase 1 | [write-up](metering-with-storage-s5.md), [results](../results/s5/), [tests](../tests/test_closed_loop.py) |
| R1: dynamic route choice in the engine (scenario files) | Done: 18 of 19 known-answer checks; Braess paradox only with re-routing; estimator choice matters | [write-up](route-choice-r1.md), [results](../results/r1/), [tests](../tests/test_route_choice.py) |
| R2: route choice with the capacity drop (per-destination JAX step) | Done: 11 of 14 known-answer checks; matches S2 exactly on one path; drop enlarges the Braess paradox | [write-up](route-choice-r2.md), [results](../results/r2/), [tests](../tests/test_route_choice_drop.py) |
| Upstream note: UNsim Python and JAX DUO break exact route ties differently | To do (needs the project lead's OK to post) | [R2 finding 4](route-choice-r2.md#findings) |
| E2: UNsim vs SUMO agreement, tolerances declared first | Done: fit for search after E2b (rankings and robust effect signs agree); metering gains depend on the uncalibrated merge priority, reported as a sensitivity | [write-up](e2-engine-agreement.md), [results](../results/e2/), [SUMO adapter](../ripple_lab/engine_sumo.py), [tests](../tests/test_engine_sumo.py) |
| E2b: capacity drop in SUMO, then E2 again | Done: memory effect gives SUMO a 7.9% drop; all primary checks pass; the ALINEA gap traced to the merge model, not the drop | [write-up](e2b-sumo-capacity-drop.md), [results](../results/e2b/), [script](../experiments/e2b_sumo_drop.py) |
| Speed limits in the UNsim engine (and SUMO via TraCI) | Done: known answers hold; crossing delay under a limit reported, not simulated | [write-up](speed-limits-unsim.md), [tests](../tests/test_speed_limits.py) |
| Benchmark environments (Gymnasium, PettingZoo), metrics, leaderboard format | v0.1 done: exact match to the engine; E1 baseline rows incl. queue override; best compliant baseline ALINEA + override (normal); none compliant on the incident | [format](benchmark-format.md), [env](../ripple_lab/env.py), [tests](../tests/test_env.py), [leaderboard](../results/benchmark/leaderboard.json) |
| Ripple map v1 (instant vs adapted) against SUMO perturbation | Run, all 61 levers: exit test not met. Instant / adapted: sign 0.55 / 0.70, ρ 0.69 / 0.77, footprint overlap 0.31 / 0.41; mostly UNsim seeing no effect from lanes on links that are not binding | [write-up](ripple-map-v1.md), [results](../results/ripple_v1/), [tests](../tests/test_ripple_dynamic.py) |
| Ripple map v1.1: field closure capacity, drop on, "verify" flag, fresh test | Closed with a narrower claim (project lead, 2 Dec 2026). Run, 70 fresh levers: declared test not met. Confident levers pass (instant / adapted: sign 0.85 / 0.84, ρ 0.88 / 0.89, Jaccard 0.62 / 0.58); flag recall 0.57 / 0.67 (needs 0.8). SUMO closures discharge 1,800 veh/h/lane (field 1,400-1,450) | [write-up](ripple-map-v1-1.md), [results](../results/ripple_v1_1/), [tests](../tests/test_closure_capacity.py) |
| Signals (fixed-time, actuated, max-pressure) and the literature-baselines exit test | Built and run 2 Dec 2026: K1-K8 pass; Kouvelas design reproduced (D1, D2, D4, D5); MP2 misses the stability rule; MP1 behind Webster fixed-time at moderate demand on the city grid (−20%), ahead at high (+13%). Proposed reading not met; closed with a narrower claim (project lead, 2 Dec 2026) | [write-up](signals-literature-and-plan.md), [results](../results/signals/), [tests](../tests/test_signals.py) |
| Upstream proposal: per-step link and node capacities in UNsim | To do (needs the project lead's OK to post) | |
| E1c tighter bound (MILP with drop), predictive control, HERO | Deferred to Phase 3 | |
| Capacity-drop and merge-ratio estimates from real data (NDW, I-24) | Not started (Phase 4 track); merge ratio added after the E2b diagnosis | [data survey](data-sources.md) |
| Decide whether `lab/` gets its own repository | Decided 2 Dec 2026 (project lead): moves to its own repository at public release | [proposal](roadmap.md#repository) |
| Public release (Ripple Lab v0.1, own repository) | Done 2 Dec 2026: this repository, history carried, v0.1.0 tagged | [plan](public-release-plan.md), [commit map](provenance-commit-map.md) |
| **Phase 2 (world model)** | **Opened 2 Dec 2026** (project lead): exit is E3 within declared tolerance on held-out cities and at least 100x faster than UXsim; 11-row checklist, first row the plan and literature note | [compass](../COMPASS.md#phase-2-exit), [roadmap](roadmap.md#phase-2--world-model-about-36-months) |
| Phase 2 plan and literature note (world model, E3 design) | Done 2 Dec 2026, approved by the project lead: UNsim truth, UXsim yardstick and speed reference; whole-city split with Hong Kong held out; tolerances T1–T6 proposed from E2 and v1.1; CPU timing protocol; own message passing on Flax NNX (jraph archived) | [note](phase2-plan-world-model.md) |
| UXsim adapter (mesoscopic engine, same scenario spec) | Stage 1 done 2 Dec 2026: U1–U6, U8, U9 pass in both modes; U7 not met (platoon granularity; U7b added and passes); UNsim agreement within about 1% without route choice, about 20% apart on `two_routes` and `braess_dynamic` (route split); C++ mode 30–97x faster than Python. Stage 2 done 2 Dec 2026: signals, speed limits and turning fractions; S1–S4, T1–T2, V1–V3 pass in both modes (S2, S4 near their limits); agreement within about 1% with a speed limit and on turning counts; oversaturated signal grids −2% to −19% TTS, swinging to +13% to +65% with the stop line capped (post-hoc sensitivity), recorded for E3's yardstick | [write-up](uxsim-adapter.md), [results](../results/uxsim_adapter/), [adapter](../ripple_lab/engine_uxsim.py), [tests](../tests/test_engine_uxsim.py) |
| Moving jams (van der Gun link model, `drop="moving"`) | Done 2 Dec 2026: link Algorithms 4–6 of van der Gun, Pel and van Arem (2017) on S2's node model, fixed splits and route choice; M1–M11 pass (M3 −13.6364 km/h, M4 5,400 veh/h, M7 −25.7 km/h against −25.0, M9 within 0.08%). `drop="ltm"` keeps the queue head at a cleared closure; `moving` lets the jam travel intact. E1 TTS +1.9% / +2.4% against `ltm`; route-choice networks unchanged. E1 is insensitive to the coasting density. Tail error fixed 2 Dec 2026 (fractional onset time for the coasting constraint, project lead's decision): tails at shock speed to 0.04% at and below capacity (were +3% to +24%), M7 −25.000 km/h | [plan and results](moving-jams-plan.md), [results](../results/moving_jams/), [tests](../tests/test_moving_jams.py) |
| Scenario generators: synthetic grids, OSM districts (Phase 2, benchmark) | Plan approved 3 Dec 2026 (all five decisions). Stage 1 done 3 Dec 2026: coasting density measured from k_C (E1 keeps 40; M1–M11, F1 pass); seeded n×n grids in two families (route choice; signals with fixed splits) with gravity demand; S1–S6 and S9 pass, S5 on 36 grids; warm run time 0.15–2.2 s for 3×3 to 10×10 at a 5 s step. Route-choice grids lock from demand level 1.05 under both drops (`drop="moving"` once at 1.00, as its paper implies: explained, not an engine fault); small signal grids gridlock under every link model | [plan and results](scenario-generators-plan.md#6-stage-1-results-3-dec-2026), [results](../results/scenario_generators/), [generators](../ripple_lab/generators.py), [tests](../tests/test_generators.py) |
| Scenario generators, stage 2: OSM districts | Done 24 Dec 2026: 48 districts of 17 cities; S2, S4, S6–S8 pass on 33, S5 missed on five by at most 1.3e-6 vehicles | [results](scenario-generators-plan.md#7-stage-2-results-osm-districts-24-dec-2026) |
| World model and E3 | Run once on held-out cities 24 Dec 2026: accuracy met (T1 99.6%, T2 1.00, T3 98.3%); error bars slightly wide; speed 880–1,527x UXsim from scenario to J, 54–87x its simulation loop (exit wording for the project lead). No learned part | [write-up](e3-world-model.md), [results](../results/e3/) |
| Ripple map from the world model | Done 24 Dec 2026: perturbation passes on held-out cities, the gradient fails | [write-up](ripple-map-gradient.md), [results](../results/ripple_world/) |
| Signal levers in the benchmark environments | Done 24 Dec 2026: equal to the engine's own run | [format](benchmark-format.md) |
| E4 and E6: network supervisor (ahead of its phase) | Run 24 Dec 2026 on held-out cities: X1–X4 as declared | [write-up](e4-supervisor.md), [results](../results/e4/) |
| What the learned local rule learned; drivers who do not all look again | Run 24 Dec 2026 on held-out cities, new days: R1, R3, R5, R7 and R10 met; R2, R4, R6, R8, R9 and R11 not | [write-up](rule-study.md), [results](../results/rule/) |
| E7: does understanding learned by watching improve the flow? | Step 1 (the planner told the truth, no learning) run 24 Dec 2026: **not passed**, no city meets all four conditions. Truth against usual belief: A −19.6% and D −10.0%, both intervals just include zero; B +0.1%, C −1.2%. Step 1b, the four cities together on 1,056 new days, run 25 Dec 2026: **not passed**, −3.6% [−7.8, +0.7]. The planner was then repaired on used days and asked again on 680 unused days near a jam, 25 Dec 2026: **passed**, −15.3% [−23.5, −7.4]; also with equal settings, and no harm on calm days. Step 2, learning by watching, 108 unseen cities, 25 Dec 2026: **not passed**, 3 of 4 conditions (50% fewer vehicles misplaced 30 minutes ahead than with the usual belief; the right of way is read back with 0.64 instead of 0.8). Step 3 only explored, on used days: −14.0% [−22.2, −5.5] total time against the usual belief, 92% of the way to the truth | [plan](understanding-plan.md), [step 2](understanding-plan.md#14-step-2-learning-it-by-watching), [exploration](understanding-plan.md#15-step-3-rehearsed-on-used-days-an-exploration), [results](../results/understanding/) |
| E7, side question: can a city be learned without trials? | Run once 25 Dec 2026, 54 practice cities, 193 days: ordinary days and then on duty **passed** (−17.6% [−28.4, −6.6] against the usual belief, no worse than with trials); ordinary days alone **not passed** (−9.0% [−21.8, +5.3]) | [write-up](ordinary-days.md), [results](../results/understanding/ordinary_days_train.json) |
| E8: an adapted Ripple against a model specialists tuned for one city | Added to the roadmap 25 Dec 2026 at the project lead's request. Not designed in detail, not run; waits for E7, a simulator whose rules we did not write, and E5 | [outline](roadmap.md#e8-against-a-model-tuned-for-one-city) |
| Upstream note: UNsim's route search stops after sqrt(nodes) + 10 rounds and misses longer fastest ways | To do (needs the project lead's OK to post) | [finding 1](overnight-2026-12-24.md#findings) |

## Update log

- **2026-12-25** — E7, can a city be learned from ordinary days? ([write-up](ordinary-days.md)). 16 ordinary days and then 8 on duty: **passed**,
  −17.6% total time against the usual belief and nothing lost against learning with trials. 24 ordinary days alone: **not passed**; the share of
  drivers who look again is often misread, and how much advice counts cannot be seen. Practice cities, one simulator.
- **2026-12-25** — Roadmap: the project lead set Ripple's final shape, a base that system builders adapt to their own city
  ([section 3](roadmap.md#the-final-shape-a-base-others-adapt-25-dec-2026)), and asked for E8, a comparison with a model tuned
  for one city ([outline](roadmap.md#e8-against-a-model-tuned-for-one-city)). Nothing of E8 has run.
- **2026-12-25** — E7 step 2, learning a city's behaviour by watching it for 24 days with random trials
  ([design and results](understanding-plan.md#14-step-2-learning-it-by-watching)). Exam on 108 unseen cities of Hong Kong, Utrecht and
  Rome: **not passed**, three of four conditions. It misplaces half as many vehicles 30 minutes ahead as the usual belief (−50.4%
  [−58.6, −42.5]) and finds the share of drivers who look again, the advice they count and the capacity drop, but how firmly the largest road
  goes first is read back only with 0.64 (0.8 asked). Neural networks that practised in 1,050 imagined cities, learning from their own
  prediction errors, meet the same three conditions but do no better than replaying the watched days with day-by-day evidence.
- **2026-12-25** — E7 step 3, *explored* on the 680 used days near a jam
  ([section 15](understanding-plan.md#15-step-3-rehearsed-on-used-days-an-exploration)): acting on what it learned, the planner has 14.0% less total time
  than with the usual belief [−22.2, −5.5] and 31.9% less than no control, close to the truth (32.9%); acting on what was learned
  in the wrong city it is worse than with the usual belief (+21%). In 24 new cities that hide several behaviours at once: −10.0%
  [−18.7, −2.9] against the usual belief on 96 new days. No pass is claimed; the sealed exam has not run.

- **2026-12-25** — E7, the planner repaired and the question of step 1 asked again near a jam
  ([results](understanding-plan.md#13-the-test-near-a-jam-result-25-dec-2026)): **passed**. On 680 unused
  days, chosen by the predictor alone because they are near a jam, a planner told what the city hides has 15.3%
  less total time than with its usual belief (95%: −23.5 to −7.4%) and 32.9% less than no control. With equal
  settings of the two planners the truth wins both ways round (−9.1% and −12.0%), and on 200 calm days it
  does no harm (−4.5% against no control). The traps repaired before: waiting counted as free, and
  random doubt about physics it had just been told. No learning yet; UNsim only.

- **2026-12-25** — E7 step 1b ([results](understanding-plan.md#10-step-1b-results-25-dec-2026)):
  the question of step 1 over all four cities together, on new days. **Not passed**:
  a planner told the truth has 3.6% less total time than with its usual belief, but the
  interval, −7.8 to +0.7%, includes zero. It does keep the planner from ruining
  days where few drivers look again (8 of 264 days to none); the gain seen in step 1 where the largest road
  goes first did not come back. As fixed beforehand, the planner is reworked before
  any learning.

- **2026-12-24** — E7 step 1, run on the project lead's word
  ([results](understanding-plan.md#8-step-1-results-24-dec-2026)): does a planner that
  is told what a city hides make its traffic better? **Not passed**: none of the four
  cities meets all four conditions fixed beforehand. Where few drivers look again
  (−19.6%) and where the largest road goes first (−10.0%) the truth has less total time, but
  both intervals just include zero; for ignored advice and a strong capacity drop
  it makes no difference. Seen afterwards: the gain comes from a few days that the
  planner with the wrong belief makes far worse. The predictor has new dials for followed advice,
  right of way at junctions and the size of the capacity drop.

- **2026-12-24** — What the learning is for, refined with the project lead
  ([roadmap, section 3](roadmap.md#what-the-learning-is-for-24-dec-2026)):
  understanding that improves the flow, not prediction for its own sake and not
  reflex alone; prove the method first, generalise after. A next step is
  proposed, E7 ([plan](understanding-plan.md)); nothing of it has run.

- **2026-12-24** — What the learned local rule learned
  ([write-up](rule-study.md)). New setting in both engines and the world
  model: the share of drivers who look at the travel times again at each
  update. On UNsim one readable number gives half to 70% of the learned rule's
  gain, but which street to avoid, the full one or the one before it, depends on the
  drivers; on UXsim no one-number rule holds up. Six of
  eleven declared tests are not met, among them that a two-number formula is most of
  the rule and that plans beat their own rule. E4's gains are smaller when only
  30% of the drivers look again; a rule trained with mixed drivers holds better
  on UNsim, not on UXsim.

- **2026-12-24** — One night under delegation
  ([log](overnight-2026-12-24.md)): city districts, world model, E3, ripple map
  from the world model, signal levers in the environments, and, ahead of its
  phase, a network supervisor with E4 and E6. UNsim's route search was found to
  stop early on irregular networks and is searched to the end in the adapter.

- **2026-12-03** — Scenario generators, stage 1 done
  ([results](scenario-generators-plan.md#6-stage-1-results-3-dec-2026)).
  - **Decision 1 in the engine:** the coasting density is a share of the
    way from k_C to k_J (default 20/130). E1 keeps k_S = 40 (S9), and M1–M11
    and F1 pass unchanged.
  - **Grids:** `generators.grid(seed, n, family, demand_vc)` builds seeded
    n×n grids with arterials every third line, in two families: route
    choice, and signals with fixed splits and a Webster plan. Gravity
    demand is scaled to v/c 1 (or a degree of saturation of 1 for signals).
  - **Tests:** S1–S6 and S9 pass. S5 passes on 36 grids (twenty declared,
    16 timing). S6 is run on route-choice grids only, since red time is
    by design.
  - **Run time:** warm 0.15–2.0 s (route choice) and 0.66–2.2 s (signals)
    for 3×3 to 10×10, 60 minutes simulated. First runs with compilation
    take 3.7–16 s. A 5 s step everywhere but one grid.
  - **Findings:**
    - A route-choice 3×3 grid gridlocks under `drop="moving"` only (TTS
      1,306.5 against 190.5 under `"ltm"`; 634.8 vehicles left waiting).
    - **Explained** (`cliff.json`):
      - A 14 veh/h hold on an arterial carrying 0.4% above q_D emits the
        coasting state (van der Gun et al. 2017, eq. 29; Corollary 1 was
        checked against the code).
      - One step of reduced intake then holds the upstream link under
        Algorithm 7, and the breakdown spreads.
      - Every route-choice grid tried (3×3 to 6×6) locks from demand
        level 1.05 under `"ltm"` as well. It is a capacity cliff, not an
        engine fault. The dataset row's demand draw for grids must take
        it into account.
    - Small signal grids (3×3, 4×4) gridlock identically under every link
      model.
  - `results/moving_jams/` was regenerated under decision 1. Every value is
    identical (at most 4e-16 relative). Only the provenance changed, and
    the share key in `sensitivity.json`, which is now measured from k_C.

- **2026-12-03** — Scenario generators: plan approved by the project lead
  as drafted ([plan](scenario-generators-plan.md)).
  - **Finding first:** the approved coasting density (40/150 of jam
    density) is refused on 30 km/h roads (k_S ≤ k_C). On 50 km/h roads it
    gives a 71 km/h backward speed, forcing steps under 8 s on 150 m blocks.
  - **Decisions:**
    1. The coasting density is measured from k_C to k_J, default 20/130,
       so E1's class keeps 40.
    2. Two grid families: route choice without signals, and signals with
       fixed splits.
    3. OSM districts use route choice, with signal tags kept as metadata.
    4. OSMnx is an optional extra, with a pinned Overpass snapshot. The
       converted networks stay out of git until the release question is
       decided.
    5. Pilot cities: Barcelona, Paris and Tokyo.
  - **Declared before code:** S1–S9 (determinism, validity, grid counts,
    connectivity, conservation, a free-flow TTS known answer, OSM lane-km,
    UXsim loading, E1 unchanged).

- **2026-12-02** — Moving jams: tail error fixed with a fractional T
  (project lead's decision;
  [plan section 9](moving-jams-plan.md#9-fractional-t-decided-2-dec-2026)).
  - **Tests declared first:**
    - F1: growing-jam tail speed within ±3% of shock theory, at 2,000 and
      1,900 veh/h/lane, k_S 30, 40, 60.
    - F2: M1–M11 unchanged.
    - F3: full suite.
  - **Three runs before they passed** (all recorded; no test changed):
    1. T alone left `ltm`'s whole-step node caps holding from the step's
       start (+24% remained at k_S 30).
    2. With the caps from the onset, F1 passed, but M1 failed by 1.6
       vehicles at zero drop: a later T switched off a look-back that
       UNsim applies.
  - **Final:** the paper's integer T stays for the look-back and
    dissolution. A second, fractional T_c drives only the coasting
    constraint, read on an exit curve kinked at the onset.
  - **Results:**
    - F1: all six cases at shock speed to 0.04% (were +2.9% to +23.8%).
    - M1–M11 pass. M7 is now −25.000 km/h (was −25.7). Every other known
      answer is unchanged.
    - E1 and route-choice TTS are unchanged.
    - Full suite: 258 passed, 5 xfailed.
  - **Next:** the scenario generators and the E3 write-up.
- **2026-12-02** — Moving jams implemented (Phase 2, L0;
  [plan and results](moving-jams-plan.md#8-results-2-dec-2026)).
  `drop="moving"` runs van der Gun, Pel and van Arem's (2017) link
  Algorithms 4–6 on S2's node model. Their characteristic searches become
  single look-backs on a triangular free branch and a linear congested
  branch. It works with fixed splits and with route choice.
  - **Diagnostic first:** on a cleared full closure, `drop="ltm"` keeps the
    queue head at the closure (outflow 5,400 = inflow, 450 vehicles never
    leave); `moving` moves the jam intact at 13.6 km/h.
  - **Known answers M1–M11 pass** as declared. Readings recorded:
    - M1 is relative to the largest count.
    - M6 is timed from the reopening.
    - M10's "leaves within one step" is read as the merge piece
      discharging at q_D within one step.
    - One undeclared consistency check was added (jitted loss equals the
      stepped run).
  - **E1:** TTS +1.9% (normal) and +2.4% (incident) against `ltm`, the
    declared direction; the route-choice networks are unchanged.
  - **Sensitivity:** −50% coasting density equals k_C, so −25% is reported.
    E1 does not depend on it (inflow stays below q_D).
  - **Finding:** a growing jam's tail runs up to one step per piece fast:
    T is set at the start of the step the shock arrives in, as in
    Algorithm 7. That is +3% at the approved k_S and +24% at k_S = 30.
    Head speeds are exact. A fractional T would fix it; decision open.
  - **Spec:** `physics.coasting_density`, as a share of jam density
    (default 40/150).
  - **Next:** the decision on the tail error, then the scenario generators
    and the E3 write-up.
- **2026-12-02** — Moving jams: plan approved by the project lead
  ([plan](moving-jams-plan.md)).
  - **Literature:** van der Gun, Pel and van Arem (2017) read in full. Their
    link model (inverted-lambda diagram, coasting state, dissolution rule) is
    the half S2 left out. Han et al. (2016) is cell-based and not adopted;
    its empirical jam head speeds (15–20 km/h) and jam outflow (about 30%
    below capacity) are kept for comparison.
  - **Decisions:** a new `drop="moving"` mode beside `drop="ltm"`; coasting
    density 0.27 of jam density (40 veh/km/lane on E1's class); one drop
    value for both discharge rates; the Phase 2 dataset uses the new mode,
    with closures, incidents and ramp surges as triggers.
  - **Declared before code:** M1–M11 (zero-drop equivalence, standing
    queue, moving jam head speed −w_D and outflow q_D, stable, dissolving and
    growing jams, conservation, discretisation, detachment at a merge,
    gradients).
  - **Next:** implementation, in the plan's order.
- **2026-12-02** — UXsim adapter, stage 2 (Phase 2, L0;
  [write-up](uxsim-adapter.md#54-stage-2-results-2-dec-2026)). Signals use
  the same signal state machine as UNsim, and red sets the approach's
  outflow to zero. Speed limits change the free speed. Turning fractions
  give each platoon an enforced route from a deterministic allocator.
  - **Known answers** (declared first): S1–S4, T1–T2 and V1–V3 pass in both
    modes. S2 (+4.8% of ±5%) and S4 (+9.8% of ±10%) are near their limits.
  - **Bugs fixed:** UXsim's C++ wrapper can stop advancing when stepped
    (float rounding of step to time to step); a closure dropped by the
    rewrite (caught by the rerun; regression test added); stage 1's numbers
    are unchanged on rerun.
  - **Against UNsim:** E1 with 80 km/h on `speed_lane_drop` +1.2% (UNsim
    TTS plus its limit delay); isolated signal −0.5%; free-flow turning
    counts within 1%. Oversaturated signal grids: −1.7% to −18.7% TTS as
    declared. Capping the stop line at capacity (post hoc, disclosed)
    swings them to +13% to +65%. UXsim's stop line discharges up to a
    vehicle per step unless capped, so the yardstick on oversaturated signal
    networks carries about 20% or more converter uncertainty, to be
    reported apart in E3.
  - **Next:** moving jams, in the approved order.
- **2026-12-02** — UXsim adapter, stage 1 (Phase 2, L0;
  [write-up](uxsim-adapter.md)). UXsim 1.15.1 (MIT) runs scenario files
  through the UNsim parser, one link per piece.
  - **Diagram:** UXsim's capacity follows from one global reaction time, so
    that time is set to reproduce the reference link class exactly, and the
    other links are capped.
  - **Known answers** (declared first): U1–U6, U8 and U9 pass in both modes.
    U7 (off-ramp shares over a 30 min window) is not met: one platoon is
    5.5% of the flow. A whole-run U7b, added afterwards, passes.
  - **Bugs fixed while building:** demand lost by UXsim's per-window platoon
    count, and the origin queue at nodes that are also destinations.
  - **Against UNsim (no capacity drop):** E1 normal +1.2% TTS and −0.1%
    discharge; incident −1.1%; Daganzo spillback +0.1%. On `two_routes`
    −21.9% and on `braess_dynamic` +20.2%: UXsim splits routes differently,
    which is the route-choice gap deferred to Phase 3.
  - **Speed:** C++ mode is 30–97x faster than Python (median of 5). The
    C++ `threads` option is slower at these sizes.
  - **Next:** stage 2 (signals, speed limits, turning fractions).
- **2026-12-02** — Phase 2 plan and literature note (L2), approved by the
  project lead ([note](phase2-plan-world-model.md)).
  - **Literature:** no published surrogate combines four things: a dynamic
    rollout, conditioning on lever settings, conservation by construction,
    and a test on whole held-out cities. Closest are the MATSim Paris GNN
    (Natterer et al., 2025) and an incident STGCN (Saroj et al., 2026), whose
    error rises from 9.7% to 13.6% on withheld locations. Hard conservation
    cuts out-of-distribution error about 10x in a cellular-automaton study
    (Bragone and Barreau, 2026).
  - **Truth and split:** UNsim is the training truth, with UXsim as the
    speed reference and cross-engine yardstick. Cities are held out whole:
    Hong Kong, one Dutch city, and one city with a different street pattern.
  - **Exit 1:** decided by J within ±15% in 90% of held-out scenarios,
    ranking ρ ≥ 0.8, ΔJ sign ≥ 0.8, and exact conservation. Link-level error
    is measured against the UNsim–UXsim gap, and interval coverage against
    85–95%; both are reported but do not decide the exit.
  - **Timing:** CPU on both sides, UXsim in its fastest mode on all cores,
    throughput at 1,000 candidates.
  - **Library:** jraph was archived in May 2025, so message passing is our
    own code on Flax NNX.
  - **Next:** the UXsim adapter, then moving jams before any dataset.
- **2026-12-02** — Phase 2 (world model) opened; scope, exit and checklist
  approved by the project lead ([compass](../COMPASS.md#phase-2-exit)).
  Exit: (1) E3, surrogate error within tolerances declared before training,
  on cities held out whole; (2) at least 100x faster than UXsim on the same
  scenarios by a declared timing protocol. The checklist carries the open
  Phase 1 rows (scenario library, UXsim adapter, moving jams, VSL feedback,
  perimeter and closure search, signals in the environments) and adds the
  rollout dataset, the conservation-structured graph model, E3 and the
  gradient ripple map. Deferred items given homes: the max-pressure tuning
  study and UNsim–SUMO route-choice alignment go to Phase 3 before E4; SUMO
  closure, drop and merge-priority calibration stay on the Phase 4 track
  (rule 8 holds until then). First step: the Phase 2 plan and literature
  note.
- **2026-12-02** — Ripple Lab v0.1.0 released as its own repository
  (`f1ymango/ripple-lab`), moved from `lab/` of `f1ymango/ripple` with its
  history ([plan](public-release-plan.md)). New front page; the experiment
  log, tracker and this update log moved here from the README; packaging,
  CI, citation metadata and contributor guidance added. A fresh install
  passes the full suite (195 passed, 3 xfailed) and the README quick start.
  Result files from before the move map to this repository's commits through
  the [commit map](provenance-commit-map.md). Phase 1 is closed; Phase 2 is
  next.
- **2026-12-02** — Literature baselines criterion closed (project lead:
  option a, narrower claim): the Kouvelas et al. (2014) design is reproduced
  in direction; the city grid, MP2's oscillation and actuated near
  saturation are reported as found; a max-pressure tuning study goes to a
  later phase. All three Phase 1 exit criteria are closed. Rule 7 landscape
  re-check added to the roadmap (section 6): the gap holds; new neighbours
  LightSim, Sim2Signal, GNN-MPC under incidents, a GCN-LSTM incident-response
  evaluator, and Tennessee's I-24 decision support. Project lead: `lab/`
  moves to its own repository at public release; open checklist rows carry
  into Phase 2.
- **2026-12-02** — Signals (L0) for the last Phase 1 exit criterion,
  literature baselines in direction (project lead: build signals, no SUMO).
  Literature and plan with directions declared first; then built: scenario
  spec v0.2 signal levers, per-incoming-link turning fractions at junctions,
  signal schedules as per-step capacities on both engine paths (signal
  approaches exempt from the capacity drop), fixed-time (Webster split),
  actuated, and Kouvelas et al.'s MP1 and MP2. Known answers K1-K8 pass
  (uniform delay exact on both paths). The Kouvelas 2x2 design is
  reproduced: each fixed-time plan carries only its own demand, MP1 carries
  both (154 vs 810-1,420 veh-h), MP1 below MP2 in 10 of 10 seeds. Not met:
  MP2 oscillates (growth up to 4.6%, "undecided"); on a 3x3 city grid MP1
  every 45 s is behind Webster fixed-time at moderate demand (−20%) and
  ahead at high (+13%); MP1 every 20 s is ahead at both (post hoc).
  Actuated beats fixed-time at low demand but does not match it at v/c
  0.95-1.0. Decision on the criterion is the project lead's.
- **2026-12-02** — Ripple map v1.1 (L3): UNsim gives closed lanes the FHWA
  work-zone capacity (scenario option, off by default), runs with the
  capacity drop, and flags levers it calls zero on links near capacity.
  Fresh test (v1 networks at 1.15 x demand plus the E1 incident, 70 levers,
  tolerances declared first): not met. The confident levers pass in both
  modes (sign 0.85 / 0.84, rank 0.88 / 0.89, footprint 0.62 / 0.58), but
  the flag catches 4 of 7 / 4 of 6 of UNsim's misses (needs 80%). The
  missed ones are mostly SUMO lane-connection changes at Daganzo's diverge;
  E1 `lane-1 M4` flips sign because of UNsim's drop (SUMO paired without
  one). SUMO's closures discharge 1,800 veh/h per open lane, against
  1,400-1,450 in the field: on closure levers SUMO is not the reference.
  Decided: the exit criterion closes with a narrower claim (confident
  levers only; flagged levers and lane levers at a diverge or merge need
  SUMO); SUMO closure and drop calibration go to the real-data track.
- **2026-12-01** — Ripple map v1 (L3): UNsim's ripple map (ΔJ, footprint,
  reach, lag; instant and adapted) against 10-seed SUMO perturbation on
  four scenarios, 61 levers. UNsim's known answers hold. Against SUMO the
  exit test is not met (instant / adapted): sign accuracy 0.55 / 0.70,
  rank correlation 0.69 / 0.77 (adapted passes), footprint overlap 0.31 /
  0.41. Most sign misses are levers UNsim calls exactly zero (lanes on
  links that are not its bottleneck; on E1 every 3→2 closure breaks down
  in SUMO, +17,900 to +36,200 veh-h); where UNsim predicts an effect its
  sign is right 91-94% of the time. SUMO lane closures could cut a
  connection (silently turning a lane closure into a turn ban); the adapter
  now never does, and the nine affected levers were rerun (150 runs).
- **2026-12-01** — E2 closed: "fit for search" by the declared rule.
  Project lead's decision on the ALINEA diagnosis: report metering gains
  with their sensitivity to the merge priority (compass rule 8) and move
  on; calibrating the merge ratio joins the real-data track.
- **2026-12-01** — ALINEA diagnosis (E2b): in both engines ALINEA does not
  prevent the lane-drop breakdown; its UNsim gain comes from keeping the
  spillback off the upstream mainline, and depends on the merge priority
  (−207 veh-h at E1's uncalibrated 0.75, about 0 at 0.95). SUMO's jammed
  merges starve the ramps on their own (1,307 veh-h waiting with no
  control vs 2 in UNsim). Matching that in UNsim (p 0.87) matches ALINEA's
  road saving too, but no single priority reproduces SUMO on both variants.
- **2026-12-01** — E2b E1 rerun (SUMO with the memory-effect drop, 100
  runs): all four primary checks pass, so the declared verdict moves to "fit
  for search". The ALINEA flip on the normal peak did not reverse; it
  became non-significant (+348 ± 199 veh-h). ALINEA's road-time saving in
  SUMO is the same with and without the drop (−351 vs −359), so E2's
  capacity-drop diagnosis is not confirmed. One collision in 100 runs.
- **2026-12-01** — Benchmark: ALINEA + queue override and fixed 600 + queue
  override rows. On the normal peak ALINEA + override is the best compliant
  baseline (−178 ± 42 veh-h); the fixed meter's lead was storage overflow.
  On the incident the override cannot keep ramp 1 within storage once the
  jam reaches its merge (176 vehicles against 120), so no metering baseline
  is compliant there; declared expectation failed and recorded.
- **2026-12-01** — Benchmark environments: `RippleEnv` (Gymnasium) and
  `RippleParallelEnv` (PettingZoo) over the UNsim engine with the drop;
  episodes reproduce `Engine.run` exactly (no control, ALINEA, speed
  limits). Leaderboard format v0.1 (score = time spent + limit delay, paired
  noisy seeds, ramp-storage guardrail) and E1 baseline rows. New optional
  `env` extra (gymnasium, pettingzoo).
- **2026-12-01** — E2b candidate C: the memory effect (Treiber and Helbing
  2003) through TraCI gives SUMO a capacity drop on both lane-drop roads; 4
  of 6 settings meet the declared rules, chosen β 1.4, τ 300 s (7.9% on 3→2,
  9.4% on 2→1). The E1 rerun with it is next.
- **2026-12-01** — Speed limits in the UNsim engine (`speed_limit` levers,
  Python and JAX paths): a limit caps its area at lanes × c(v) from the
  triangular diagram; the LTM's free-flow delay under the limit is reported
  as `limit_delay_veh_h`, not simulated. Known answers hold: a 20 km/h zone
  before a 3→2 lane drop passes 3,913 veh/h and prevents the breakdown
  (3,600 without). SUMO adapter sets limits through TraCI. Done while the
  E2b memory-effect screening ran.
- **2026-12-01** — E2b screening: 14 SUMO vehicle-type settings (EIDM,
  Krauss with reaction delay) against rules declared first; none gives a
  5-20% drop with 1,800 veh/h/lane discharge on both lane-drop roads. EIDM's
  drop depends on the merge (9-19% at 2→1, 1-5% at 3→2). Found and fixed a
  queue-onset artefact in the lane-drop measure (also in E2's calibration
  check; E2's `tau` unaffected). SUMO adapter now takes any car-following
  model and counts collisions.
- **2026-11-30** — E2: new SUMO adapter (scenario files in, same measures
  out) and the UNsim-vs-SUMO comparison under a protocol declared before
  any run. SUMO calibrated on lane-drop networks to UNsim's queue discharge.
  Metering rankings agree (ρ 0.9, 1.0) and 8 of 9 significant effects share
  their sign, Braess included; ALINEA on the normal peak flips (UNsim −207,
  SUMO +329 veh-h) because default SUMO shows almost no capacity drop
  (about 1%). Declared verdict: screening only, SUMO in the loop. Route-choice
  networks do not yet compare. Follow-up awaits the project lead
  ([write-up](e2-engine-agreement.md)).

- **2026-11-30** — R2: the LTM capacity drop now runs with route choice,
  inside UNsim's per-destination DUO step, with lane closures, meters and ramp
  storage. Equal to UNsim's DUO with no drop and to S2's step on a single path
  (within 4·10⁻¹⁵); two-route and Braess answers hold with `avg_density`
  (11 of 14 declared checks). The drop enlarges the Braess paradox (+346 s
  per trip with logit routing, from +238 s). The three misses come from hard
  route switching with the `multipoint` estimator draining short queues.
  Found that UNsim's Python and JAX DUO break exact route ties differently.
  Dynamic route choice row closed; next is E2
  ([write-up](route-choice-r2.md)).

- **2026-11-30** — R1: dynamic route choice from scenario files
  (`behaviour.model = "dynamic_user_optimum"`) on UNsim's DUO, in Python and
  JAX. Checked against hand-derived answers with tolerances declared first:
  two routes, Daganzo spillback and a dynamic Braess network; 18 of 19 checks
  pass. The bridge adds 113 s per trip once drivers re-route and nothing with
  routes fixed. UNsim's default travel-time estimator overstates the queue
  drivers accept on long links; hard DUO's route switching costs up to 12.5%
  on a symmetric network (the one miss). Fixed a stepping pitfall (route
  trees recomputed every step). Not yet combined with the capacity drop (R2)
  ([write-up](route-choice-r1.md)).

- **2026-11-30** — S5: the engine now enforces ramp storage (`storage=True`,
  120 vehicles per ramp in E1) for every controller. Rerunning S3 and S4
  with it, the optimisers' gain over ALINEA shrinks from −35% to −9% (best
  plan, normal peak) and to none with the incident; MPC keeps a median −10%
  on the normal peak. Most of the earlier gain came from storage real ramps
  lack; the remaining headroom needs other levers. Metering thread closed
  for Phase 1; next is route choice, then E2. Added
  [COMPASS.md](../COMPASS.md) to keep steps on the Phase 1 checklist, and the
  30 Nov landscape re-check to the roadmap's section 6
  ([write-up](metering-with-storage-s5.md)).

- **2026-11-29** — S4: closed-loop metering under demand noise. MPC
  (CMA-ES re-optimisation every 10 minutes from the current state) beats
  ALINEA in all 10 demand realisations on both peaks: median −32% (normal)
  and −10% (incident). It also improves on S3's plan with nominal demand
  (2,452 against 2,944). S3's plan run open loop, or with integral feedback
  on its densities, is unreliable once demand moves. Caveat: the optimisers
  have no ramp-storage limit and store up to about 1,500 vehicles on the
  ramps, so ramp-queue limits come next
  ([write-up](closed-loop-metering-s4.md)).

- **2026-11-29** — S3: metering with the drop in the model. The gradient's
  failure is the hysteresis Cao et al. (2021) describe: a small plan change
  decides whether a queue clears, worth about 1,000 veh-h, and gradients do not
  see that jump (Suh et al., 2022). CMA-ES on 10-minute plans, batched in JAX,
  then a gradient polish reaches 2,926 veh-h on the normal peak (−35% vs
  ALINEA, two seeds within 1%). Open-loop plans near breakdown are fragile;
  feedback is next ([write-up](metering-with-drop-s3.md)).

- **2026-11-29** — S2: capacity drop in the LTM after van der Gun et al.
  (2017), in our own JAX step around UNsim's demand, supply and node
  functions. No ghost queue; delays within 4% (normal) and 1% (incident) of
  the CTM, and the gap is the CTM's cell-size dependence (the LTM gives the
  same delay at 0.5, 0.25 and 0.125 km). Gradient metering with the drop beats
  ALINEA by about 10% but cannot hold its best plans yet
  ([write-up](ltm-capacity-drop-s2.md)).

- **2026-11-29** — Phase 1 opened with the S1 engine spike. UNsim reproduces
  our corridor engine without capacity drop, its gradients are correct, and
  gradient descent on a metering plan reaches the LP bound once meters are
  parametrised as fractions (Reilly et al., 2015). Capacity drop needs an
  LTM-specific model. **Decision: build Phase 1 on UNsim** (JAX). The spike's
  adapter is now `ripple_lab/engine_unsim.py`, which reads scenario files
  directly; UNsim and JAX are regular lab dependencies
  ([write-up](engine-spike-s1.md)).

- **2026-11-29** — Phase 0 closed. Tool survey found UNsim (a differentiable
  network engine with route choice) and GMNS (a network data standard); the
  scenario specification v0.1 builds on GMNS and both Phase 0 scenarios now
  live in files that reproduce E0 and E1 exactly. Loading from a file exposed
  and fixed a bug: integer ramp capacities truncated ALINEA's rates (E1 and
  E1b used float capacities and are unaffected)
  ([survey](tool-survey.md), [spec](scenario-spec.md)).

- **2026-11-28** — E1b: literature review first, then an optimal-control
  lower bound (LP) and speed-limit control. The bound confirms that about 63%
  of the delay is avoidable in principle; simple speed-limit feedback gets
  19–30% of the way ([results](../results/e1b/e1b_mainstream.json)).

- **2026-11-28** — E1: corridor engine with capacity drop, ALINEA metering,
  and a visual report (time-space charts, animated playback). Local metering
  saves about 4%; preventing breakdown is worth far more
  ([results](../results/e1/e1_metering.json)).

- **2026-11-28** — Phase 0 opened: lab package, static UE/SO solver, ripple
  scan, E0 passed ([results](../results/e0/e0_braess.json)); data-source survey
  recommends NDW (Netherlands) as the real-data anchor
  ([survey](data-sources.md)).
