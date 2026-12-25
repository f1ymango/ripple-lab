# E3: does a world model trained on many networks predict unseen cities?

**Phase 2, layer L2.** Written 24 Dec 2026, 03:50, before any training and
before any held-out run was generated. Sections 1-4 are fixed; results go
into section 5. Delegated decisions: [overnight log](overnight-2026-12-24.md).

## 1. The model

Two parts ([world_core.py](../ripple_lab/world_core.py),
[world_model.py](../ripple_lab/world_model.py)):

- **Physics that must hold.** An aggregate link transmission model at the
  engine's 5 s step. Whatever leaves a link enters another, leaves the
  network or stays, so vehicles are conserved for any parameters.
- **Response that is modelled or learned.** Once per 5 min: the fastest way
  on from every link under the times drivers see, plus advice and closures.
  Once per minute: how each link's outflow splits, from the destinations of
  the vehicles on it. A graph network then corrects the splits and the links'
  sending and receiving capacities, once per 5 min, from dimensionless local
  features (`closure.py`). It starts at zero correction, so **the model without
  learning is a declared baseline**, and learning has to beat it.

Why this form: Bragone and Barreau (2026) found hard conservation to help
most out of distribution; the roadmap asks for learning only where physics is
open (section 3); and the aggregate core with true splits reproduced the
engine's total time within about 3% (90th percentile) on five training
districts, so the splits are what matters.

Uncertainty: an ensemble of four corrections, then conformal scaling on the
validation cities.

## 2. Truth runs

UNsim, `drop="moving"`, route choice every 5 min, 5 s step, 60 min
([rollout.py](../ripple_lab/rollout.py),
[world_data.py](../experiments/world_data.py)). Demand is generated (G3).
Demand levels 0.5-1.0 for about 80% of runs and 1.0-1.3 for 20%; each origin
varies (20% between origins, 10% between periods, log-normal). Half the runs
have an incident. Levers: entry gates, speed limits, lane closures, link
closures with diversion, route advice ([settings.py](../ripple_lab/settings.py)).

| Set | Networks | Runs |
|---|---|---|
| Training | 27 districts in 9 cities; 48 synthetic grids | 120 each; 40 each |
| Validation (choices, early stopping, calibration) | 6 districts in 2 cities | 60 each, and 12 cases x 16 settings |
| **Held out, used once** | 9 districts in Hong Kong, Utrecht, Rome | 12 cases x 16 settings each |
| Reserve, for one retry | 6 districts in 3 cities | as held out |

A **case** is one situation (demand, perhaps an incident) with 16 lever
settings applied from minute 15: do nothing, then single levers of each kind
in turn, every third paired with a second one.

## 3. Declared tests

The model starts from an empty network at minute 0 and is given demand,
incident and lever settings, never a true state. The 30 min horizon is
minutes 15-45; J is the time spent in that window (on links and waiting to
enter). Minutes 15-30 and the full hour are reported.

| # | Test on held-out cities | Pass |
|---|---|---|
| T1 | J within 15% of UNsim | at least 90% of runs |
| T2 | Spearman correlation of dJ over a case's 15 settings | median at least 0.8 |
| T3 | Sign of dJ, where the true dJ exceeds max(2 veh-h, 2% of J) | at least 0.8 |
| T4 | Link counts and travel times, relative MAE on do-nothing runs | at most the UNsim-UXsim gap on the same runs |
| T5 | 90% intervals for J and link counts | cover 85-95% |
| T6 | Conservation: entered + waiting = demand; on links = in - out | to single precision (1e-5 of all vehicles) |

**Exit 1** is met when T1, T2, T3 and T6 pass, as approved on 2 Dec 2026.
Results are also given without learning, by city, and apart for runs with
more than 50 vehicles stuck at the end.

**Known-answer tests before training** (tests/test_world_model.py): K1
conservation with random corrections; K2 an empty network stays empty; K3 a
closed link takes nobody in; K4 no link sends more than it holds or exceeds
its storage; K5 relabelling links changes nothing.

## 4. Timing protocol (exit 2)

Ryzen 7 9800X3D (8 cores, 16 threads), CPU on both sides, nothing else
running. One held-out district per city, minutes 0-45.

- UXsim 1.15.1, C++ mode, platoons of 5, one process per run on all cores.
  Two spans are reported: simulation only (`exec_simulation`), and from a
  ready scenario to J as declared on 2 Dec. **The exit uses the shorter one**,
  the stricter reading.
- World model: N = 1, 100, 1,000 candidate settings, throughput and latency,
  compile time apart.
- **Exit 2** is met at 100x UXsim's throughput for N = 1,000. UNsim's own
  time is reported. GPU figures, if any, are reported apart.

## 5. Frozen before the held-out run (24 Dec 2026, 05:40)

Decided on the validation cities only; nothing in sections 3 and 4 changed.

- **The model carries no learned correction.** The first physics core was
  wrong in five ways (overnight log, finding 3). Repaired, it needs no
  learning: on validation, networks trained for 12 minutes on the repaired
  core gave T1 99.6% and 99.7% against 99.7% without, and a lower T2 (0.92
  against 0.996). The simpler model is run. The question E3 asks, whether
  **one** model serves unseen cities, stays the same; what has changed is that
  its generality comes from physics and an explicit route response, not from
  training. This departs from the plan of 2 Dec, which expected a trained
  graph network.
- **Junction shares** (section 1 says once per minute) are refreshed 13 times
  per five-minute route period, most often right after a route update.
- **What the trained networks are for.** Four of them (two widths, two seeds)
  give the error bars: the spread of their predictions around the model's,
  plus a floor, times a factor that covers 90% on validation
  (`experiments/e3_bands.py`; fitted on one validation city, the bars cover
  85-94% on the other).
- **T4 runs** are the do-nothing runs without an incident, because the UXsim
  adapter has no counterpart to a partly blocked link here. Travel time is
  minutes spent on a link per vehicle leaving it, over minutes 15-45, for
  links at least 10 vehicles leave.
- **Speed.** Section 4 stands. On validation the model runs about 13,000
  45-minute rollouts per second on the largest district, 67x UXsim's bare
  simulation loop there and more than 1,000x from scenario to J. The exit
  uses the shorter span, so it may well not be met on large districts.
- Validation, for comparison: T1 99.7%, T2 0.996, T3 0.95, T5 90% (fitted),
  link counts 6% off UNsim (UXsim: 111%).

## 6. Results (24 Dec 2026, held-out cities, run once)

Nine districts of Hong Kong, Utrecht and Rome; 12 situations each, 16 lever
settings per situation, 1,728 UNsim runs
([results](../results/e3/held-out_unlearned.json),
[speed](../results/e3/speed_held-out.json)).

| Test | Declared | Result | |
|---|---|---|---|
| T1 J within 15% | at least 90% of runs | 99.6% (median error 0.07%, 90th percentile 1.3%; all 62 gridlocked runs within) | met |
| T2 rank of settings, median | at least 0.8 | 1.00 (worst tenth of cases: 0.86) | met |
| T3 sign of clear effects | at least 0.8 | 98.3% of 299 | met |
| T4 against UXsim (reported) | no worse than UXsim | link counts 3.9% off UNsim (UXsim 105%), link travel times 2.2% (UXsim 37%) | met |
| T5 coverage of 90% intervals (reported) | 85-95% | J 95.3%, link counts 96.6% | **not met**: the bars are slightly too wide |
| T6 conservation | 1e-5 | 4.3e-6 | met |

**Exit 1 (accuracy on unseen cities) is met.** Weakest district: Tuen Mun,
96.4% of runs within 15%.

**Exit 2 (100x UXsim's throughput) depends on which span is timed**, at
N = 1,000 candidates, 45 simulated minutes, same machine:

| District | links | World model, runs/s | UXsim simulation loop only | UXsim scenario to J |
|---|---|---|---|---|
| hongkong-aberdeen | 96 | 68,838 | 54x | 880x |
| utrecht-centrum | 80 | 87,457 | 87x | 1,085x |
| rome-termini | 185 | 26,388 | 54x | 1,527x |

By section 4 of this document, which says the exit uses the shorter span, it
is **not met** (54-87x). By the span approved on 2 Dec 2026 (scenario ready
to J returned) it is met (880-1,527x). Section 4's wording was the stricter
reading added by the delegate that night. Which one closes Phase 2 is left to
the project lead.

**Where it is weaker, and how hard the tests are** (raised by an independent
review of this page). T1 is the easy one: on the validation cases 86% of lever
settings change J by less than 15% anyway. T2, T3 and the regret carry the
evidence. The worst tenth of cases ranks settings at 0.46 in Mong Kok and San
Giovanni; Tuen Mun is 15% off on link counts and loses 1.4% of J by picking the
model's favourite setting. T4 covers the 54 do-nothing runs without an
incident; over all 1,728 runs link counts are 5.5% off. UXsim's 105% is a pooled
sum driven by districts where it locks up; its median error in time on links is
7.7%.

**What this does and does not show.** The world model reproduces UNsim, not
real traffic. It shares UNsim's assumptions (link model, merge rule, everyone
on the currently cheapest route), and that is why it transfers so well: it is
a fast re-implementation of the same physics with a cheaper description of
where drivers are heading, not a network that learned traffic from data. The
agreement with UXsim, another simulator, is far looser.
