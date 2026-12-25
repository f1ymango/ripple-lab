# Ripple Lab compass

Read this before choosing the next step. Update it whenever a step closes or
the focus changes. Roadmap: [docs/roadmap.md](docs/roadmap.md).
Tracker: [docs/research-log.md](docs/research-log.md#tracker).

## What Ripple is for

Improving traffic *because* it understands how traffic flows (project lead,
24 Dec 2026; [roadmap](docs/roadmap.md#what-the-learning-is-for-24-dec-2026)).
Prediction is a means; a reflex that works is a rival and a fallback. Before
choosing a step, ask: does it bring us closer to showing that learned
understanding improves the flow? First prove the method, then generalise.

Its final shape is a base that system builders adapt to their own city (project
lead, 25 Dec 2026;
[roadmap](docs/roadmap.md#the-final-shape-a-base-others-adapt-25-dec-2026)).
Whether that saves effort against a model tuned for one city is
[E8](docs/roadmap.md#e8-against-a-model-tuned-for-one-city). It waits for E7,
another simulator and E5: do not start it before.

## Where we are

- **Phase:** 2 — World model (L2 learned surrogate, with the gradient ripple
  map at L3; plus the L0 and benchmark rows carried over from Phase 1).
  Roadmap [section 9](docs/roadmap.md#phase-2--world-model-about-36-months),
  about 3–6 months. **Opened 2 Dec 2026** (scope, exit and checklist
  approved by the project lead).
- **Current focus (24 Dec 2026):** every row of the Phase 2 checklist has been
  run, overnight and under delegation ([log](docs/overnight-2026-12-24.md)).
  **Waiting for the project lead:** (1) whether exit 2 (speed) is met, which
  depends on the span timed; (2) done: the overnight pull request is
  merged on the project lead's word, 25 Dec 2026;
  (3) whether to open Phase 3, whose main experiment, E4, was run ahead of its
  phase ([below](#work-done-ahead-of-its-phase)); (4) how
  E7 goes on ([plan](docs/understanding-plan.md)): whether understanding learned
  by watching improves the flow. Steps 1 and 1b
  (24 and 25 Dec 2026) are **not passed**. The planner was then repaired on used days,
  as the project lead asked, and the question put again on 680 unused days near a jam:
  **passed**, 15.3% less total time with the truth than with the usual belief
  ([results](docs/understanding-plan.md#13-the-test-near-a-jam-result-25-dec-2026)). Step 2,
  learning a city's behaviour by watching it, was examined on 108 unseen cities and is
  **not passed**, by one of four conditions: it halves the error of foresight (−50%), but how
  firmly the largest road goes first is read back only coarsely (0.64, 0.8 asked)
  ([results](docs/understanding-plan.md#14-step-2-learning-it-by-watching)). Explored on used days,
  acting on the learned belief brings 14.0% less total time than the usual one, 92% of the way to the truth
  ([section 15](docs/understanding-plan.md#15-step-3-rehearsed-on-used-days-an-exploration)).
  Without trials (25 Dec 2026, practice cities): learning from ordinary days and then **on duty passed**, ordinary days
  alone **did not** ([ordinary days](docs/ordinary-days.md#6-result-25-dec-2026-1718)).
  **For the project lead:** repeat step 2 with more days watched, or accept the coarse reading; then whether
  to open step 3's sealed exam (Rotterdam, Lisbon, Taipei). Do not run it before that word.
- **Earlier focus (set 2 Dec 2026):** the Phase 2 plan is approved
  ([note](docs/phase2-plan-world-model.md)). UXsim adapter done, stages 1
  and 2 ([write-up](docs/uxsim-adapter.md)); on oversaturated signal
  networks its yardstick carries about 20% converter uncertainty, recorded
  for E3. Moving jams done: `drop="moving"` (van der Gun et al. link model)
  passes M1–M11 ([plan and results](docs/moving-jams-plan.md)); growing
  jams' tails now move at shock speed (fractional onset time, decided by
  the project lead; section 9 of the plan). Scenario generators: plan
  approved; stage 1 (synthetic grids) done. The route-choice grids have a
  capacity cliff: they lock from a demand level of 1.05 under both drops,
  and `drop="moving"` once at 1.00, following its paper
  ([plan and results](docs/scenario-generators-plan.md#6-stage-1-results-3-dec-2026)).
  Next, stage 2 (OSM districts), then the E3 write-up with its numbers
  fixed before training.
- **Phase 1:** closed 2 Dec 2026, v0.1.0 released; its record is
  [below](#phase-1-record-closed-2-dec-2026).
- **Scope:** generate a rollout dataset across many networks with randomised
  interventions; train a conservation-structured graph model with
  uncertainty; run **E3** on held-out cities; compare gradient-based ripple
  maps with perturbation. The carried-over rows widen the engine, the
  controllers and the scenario library the dataset is drawn from.
- **Out of scope for Phase 2:** the network supervisor, MPC and RL policies,
  E4 and E6 (Phase 3). Real-data calibration and E5 are the Phase 4 track,
  which runs in parallel (roadmap section 9) but is not part of Phase 2's
  checklist or exit.

## Phase 2 exit

Taken from roadmap section 9 ("surrogate error within declared tolerance on
unseen networks and at least two orders of magnitude faster than the
mesoscopic engine"), stated so each can be tested:

1. **Accuracy on unseen networks (E3).** On networks from cities held out
   whole from training (not held-out seeds of training networks), the
   surrogate's prediction error is within the tolerance declared in the E3
   write-up. The write-up fixes, before any training run: the error metrics
   (at least link flow or density, link travel time and network cost J), the
   horizon (within 15–60 min, roadmap section 4), the reference engine whose
   rollouts are the truth, the train / held-out split, and the tolerance
   values. If not met, the roadmap's fallback applies: generality becomes a
   per-network calibration pipeline.
2. **Speed.** On the same held-out scenarios and horizon, on the same machine,
   the surrogate evaluates candidate settings at least 100x faster than the
   mesoscopic engine (UXsim, through the adapter in the checklist). The timing
   protocol (single rollout and batched throughput, compile time excluded or
   not, how UXsim is parallelised) is declared with E3 before timing.

## Phase 2 checklist

| Item | Layer | Status |
|---|---|---|
| Phase 2 plan and literature note: world-model literature (conservation-structured graph models, uncertainty), E3 design with tolerances and timing protocol declared, train / held-out city split, JAX graph-network library chosen (licence checked) | L2 | Done 2 Dec 2026: approved by the project lead (UNsim truth, UXsim yardstick and speed reference; held-out Hong Kong, a Dutch city and a pattern-different city; T1–T3 and T6 decide the exit; CPU timing at N = 1,000; own message passing on Flax NNX) ([note](docs/phase2-plan-world-model.md), [decision](docs/phase2-plan-world-model.md#decision-2-dec-2026)) |
| Scenario library: textbook networks, synthetic grids, OSM-built districts from several cities (Aberdeen and Tuen Mun among them, as the real-data cases), incident and event sets (carried from Phase 1) | benchmark | Done 24 Dec 2026 (delegated): stage 1, seeded grids (3 Dec); stage 2, 48 OSM districts of 17 cities, checked on 33 (S2, S4, S6-S8 pass; S5's 1e-9 bound is missed on five by at most 1.3e-6 vehicles). Random demand and incidents in `settings.py` and `days.py`. No signals on route-choice districts, no event sets ([results](docs/scenario-generators-plan.md#7-stage-2-results-osm-districts-24-dec-2026)) |
| UXsim mesoscopic adapter, same scenario spec (licence checked); needed as the speed reference for the exit (carried from Phase 1) | L0 | Stage 1 done 2 Dec 2026 (UXsim 1.15.1, MIT): known answers pass except U7 (platoon granularity, recorded); matches UNsim within about 1% without route choice, about 20% apart on the two route-choice networks; C++ mode 30–97x faster than Python. Stage 2 done 2 Dec 2026: signals, speed limits and turning fractions pass their known answers in both modes; within about 1% of UNsim with a speed limit and on turning counts; oversaturated signal grids −2% to −19% TTS, sensitive to the stop-line setting (+13% to +65% capped, post hoc), recorded for E3 ([write-up](docs/uxsim-adapter.md)) |
| Moving jams (inverted-lambda link model) (carried from Phase 1) | L0 | Done 2 Dec 2026: van der Gun et al. (2017) link model on S2's node model as `drop="moving"` (fixed splits and route choice); M1–M11 pass (head speed −13.64 km/h and outflow q_D exact, zero-drop equal to UNsim, gradients match finite differences). E1 TTS +1.9% (normal) and +2.4% (incident) against `drop="ltm"`. Tail error fixed 2 Dec 2026 with a fractional onset time for the coasting constraint: growing-jam tails at shock speed to 0.04% (were up to +24%), zero-drop still equal to UNsim, E1 unchanged ([plan and results](docs/moving-jams-plan.md#9-fractional-t-decided-2-dec-2026)) |
| Feedback speed-limit (VSL) controller (carried from Phase 1) | L0 | Done 24 Dec 2026: `SpeedLimits` in `supervisor.py`, tuned as an E4 baseline ([E4](docs/e4-supervisor.md)) |
| Perimeter (MFD gating) and static closure-search controllers (carried from Phase 1) | L0 | Done 24 Dec 2026: `Perimeter` (PI gating) and the closure search of E4 (one closure, searched with the world model every five minutes) ([E4](docs/e4-supervisor.md)) |
| Signal levers in the Gymnasium/PettingZoo environments (carried from Phase 1) | benchmark | Done 24 Dec 2026: max-pressure through the environment equals its engine run ([format](docs/benchmark-format.md#known-answers-declared-before-the-tests-ran)) |
| Rollout dataset: randomised UNsim rollouts (the training truth; UXsim rollouts on the held-out scenarios as the cross-engine yardstick, project lead 2 Dec 2026) over many real and synthetic networks, demands, incidents and lever settings; merge priority randomised over at least 0.75–0.95 while uncalibrated (rule 8) | L2 | Done 24 Dec 2026, reproducible from seeds (`experiments/world_data.py`; files not in git). Merge priority was **not** randomised: the engine's parameter only sets on-ramps against mainlines, and districts have none. E4 varies the larger road's priority instead |
| Conservation-structured graph model with uncertainty: predicts inter-cell flows, updates counts by conservation (known-answer test: vehicles neither created nor lost) | L2 | Done 24 Dec 2026, **without a learned part**: a conserving link-transmission core with an explicit route response, plus a trained graph network that improved nothing on validation and only supplies the error bars ([E3](docs/e3-world-model.md)) |
| E3: surrogate on held-out cities against the declared tolerances; speed against UXsim by the declared protocol | L2 | Run once 24 Dec 2026. Accuracy met (T1 99.6%, T2 1.00, T3 98.3%, T6); error bars slightly too wide (T5 not met, reported only). Speed: 880–1,527x UXsim from scenario to J, 54–87x its bare simulation loop; the write-up had bound the exit to the second, so **the project lead decides whether exit 2 is met** ([results](docs/e3-world-model.md#6-results-24-dec-2026-held-out-cities-run-once)) |
| Gradient-based ripple map against perturbation (sign, rank, footprint, as in v1.1; reference engine and tolerances declared first) | L3 | Done 24 Dec 2026: perturbing the world model passes on held-out cities (sign 1.00 / 0.96, rank 0.94 / 0.97, footprint 0.92 / 0.87); the gradient fails all three ([write-up](docs/ripple-map-gradient.md)) |

## Deferred from Phase 1 to a later phase

| Item | Proposed home | Reason |
|---|---|---|
| Declared max-pressure tuning study (decision interval, MP1 vs MP2 on the city grid) | Phase 3, before E4 | E4's exit compares the supervisor with the best single-lever baseline; that baseline is only fair if max-pressure is tuned by a declared study. Phase 2's exit does not depend on it |
| SUMO closure capacity and capacity-drop calibration; merge-priority calibration | Phase 4 (real-data track) | Needs field data (NDW, I-24); already on the tracker as the Phase 4 track. Rule 8 stays until it lands |
| Aligning route-choice dynamics between UNsim and SUMO | Phase 3, before E4 and problem B | Adapted-mode effects and Braess-type gains need validated route response. The UXsim adapter (Phase 2) gives a third engine to arbitrate; a first three-way look can be proposed when it lands |

## Phase 1 record (closed 2 Dec 2026)

Kept as written at the close; open rows were carried into the Phase 2
checklist above (project lead, 2 Dec 2026).

- **Phase:** 1 — Ripple Lab v0.1: engine and benchmark (L0 physics engine
  and local loops, plus the benchmark around it). **Closed 2 Dec 2026**
  (exit criteria met, v0.1.0 released); Phase 2 not yet opened.
- **Phase 1 exit:** E2 tolerances met (done); literature baselines
  reproduced in direction (closed 2 Dec 2026 with a narrower claim: the
  Kouvelas design, [decision](docs/signals-literature-and-plan.md#decision-2-dec-2026));
  ripple map matches SUMO
  perturbation on the test set (closed 2 Dec 2026 with a narrower claim:
  confident levers only, [decision](docs/ripple-map-v1-1.md#decision-2-dec-2026)).
- **Current focus (set 2 Dec 2026):** E2 closed. Declared verdict "fit for
  search" (after E2b gave SUMO a capacity drop), with one caveat from the
  ALINEA diagnosis: the size of a metering gain depends on the merge
  priority, which is uncalibrated (ALINEA on E1: −207 veh-h at 0.75, about 0
  at 0.95). Decided by the project lead: report that sensitivity (rule 8)
  and move on; calibration goes to the real-data track
  ([write-up](docs/e2b-sumo-capacity-drop.md#diagnosis-why-alinea-differs-1-dec-2026)).
  Ripple map v1 run (1 Dec 2026): the exit test "ripple map matches SUMO
  perturbation" is **not met**. UNsim ranks adapted levers like SUMO (ρ
  0.77; instant 0.69) but calls lanes on non-binding links exactly zero,
  where SUMO sees lane-changing losses; signs 0.55 / 0.70, footprint
  overlap 0.31 / 0.41.
  Ripple map v1.1 run (2 Dec 2026, fresh test, tolerances declared first):
  **not met**. With field closure capacity and the drop, the levers UNsim is
  confident about pass in both modes (sign 0.85 / 0.84, ρ 0.88 / 0.89,
  Jaccard 0.62 / 0.58), but the "verify" flag catches only 4 of 7 / 4 of 6
  of its misses (SUMO lane-connection effects at a diverge, which the flag
  cannot see). SUMO's closures lose no capacity (1,800 veh/h/lane; field
  1,400-1,450).
  Decided by the project lead (2 Dec 2026): option (a), the narrower claim;
  option (c), SUMO closure and drop calibration, goes to the real-data track.
  Decided by the project lead (2 Dec 2026): meet the remaining exit
  criterion, literature baselines in direction, by building signals (no
  SUMO in the comparison). Built and run the same day
  ([write-up](docs/signals-literature-and-plan.md#6-results-2-dec-2026)):
  known answers K1-K8 pass; the Kouvelas et al. (2014) design is reproduced
  (fixed-time carries only its own demand, MP1 carries both, MP below
  mismatched fixed-time, MP1 below MP2); MP2 oscillates and misses the
  stability rule; on the 3x3 city grid MP1 is **behind** Webster fixed-time
  at moderate demand (−20%) and ahead at high (+13%), with a strong
  dependence on the MP decision interval (post hoc). Proposed reading not
  met (D3 for MP2, D6).
  Decided by the project lead (2 Dec 2026): option (a), the narrower claim
  (Kouvelas design reproduced; city grid, MP2 and actuated near saturation
  reported as found). A declared max-pressure tuning study goes to a later
  phase.
  **All three Phase 1 exit criteria are now closed.** Rule 7 re-check done
  ([roadmap section 6](docs/roadmap.md#6-existing-solutions-and-their-gaps)):
  the gap holds; new neighbours LightSim (signals benchmark), a GCN-LSTM
  incident-response evaluator (I-4) and GNN-MPC under incidents.
  Decided by the project lead (2 Dec 2026): `lab/` moves to its own
  repository at public release; the checklist rows still open (moving jams,
  UXsim adapter, VSL feedback, perimeter and closure search controllers,
  scenario library, signals in the benchmark environments) carry into
  Phase 2.
  Released 2 Dec 2026 as v0.1.0 in its own repository, `f1ymango/ripple-lab`
  ([plan](docs/public-release-plan.md); no PyPI yet). **Phase 1 is closed.**
  Next: the project lead opens Phase 2 (world model; roadmap section 9) and
  its checklist, which starts with the rows carried over above.
  Aligning route-choice dynamics between UNsim and SUMO remains open.
- **E2 (roadmap section 5):** "Do the fast engines agree with SUMO enough to
  search with?" Cross-engine comparison, tolerances declared in advance. If
  no: fast engines only for screening, SUMO kept in the loop. (Earlier docs
  loosely called E2 "a network with route choice"; route choice is a
  prerequisite, not E2 itself.)

### Phase 1 checklist

| Item | Layer | Status |
|---|---|---|
| Engine choice (S1: UNsim, JAX) | L0 | Done |
| Capacity drop (S2) | L0 | Done |
| Ramp metering, lane closures, per-step capacities | L0 | Done |
| Ramp storage guardrail (`storage=True`) | L0 | Done (S5) |
| Restart and predict from any state; demand noise | L0 | Done (S4) |
| Dynamic route choice from scenario files | L0 | Done (R1, R2) |
| E2: UNsim vs SUMO agreement, tolerances declared first (needs a SUMO adapter) | benchmark | Done: fit for search by the declared rule (after E2b's SUMO drop); metering gains reported with merge-priority sensitivity (rule 8); route-choice networks still differ |
| Speed limits | L0 | Done: UNsim (capacity c(v), both paths; unsimulated crossing delay reported) and SUMO via TraCI ([write-up](docs/speed-limits-unsim.md)) |
| Signals (fixed-time, actuated, max-pressure) | L0 | Done: UNsim, both paths, spec v0.2; known answers K1-K8 pass ([write-up](docs/signals-literature-and-plan.md)); not yet in the benchmark environments |
| Moving jams (inverted-lambda link model) | L0 | Done 2 Dec 2026, Phase 2 ([plan and results](docs/moving-jams-plan.md)) |
| Mesoscopic (UXsim) and SUMO adapters, same scenario spec | L0 | SUMO done (E2); UXsim done 2 Dec 2026, Phase 2 ([write-up](docs/uxsim-adapter.md)) |
| Scenario library (textbook, grids, OSM districts, incidents) | benchmark | Five scenarios so far (adds two routes, Daganzo spillback, dynamic Braess) |
| Reference controllers (fixed-time, actuated, max-pressure, ALINEA, VSL, perimeter, closure search) | L0 | ALINEA, fixed-time (Webster), actuated, max-pressure (Kouvelas MP1, MP2); VSL feedback, perimeter and closure search not started |
| Ripple map v1 by perturbation (instant vs adapted) | L3 | Run: exit test not met (adapted ranks agree; signs and footprints miss levers on non-binding links) ([write-up](docs/ripple-map-v1.md#results-1-dec-2026)) |
| Ripple map v1.1: closure capacity from the literature, capacity drop on, low-confidence flag, fresh test with tolerances declared first (project lead, 1 Dec 2026) | L3 | Done 2 Dec 2026, narrower claim (project lead): declared test not met (flag recall short). Confident levers pass (sign 0.85 / 0.84, ρ 0.88 / 0.89, Jaccard 0.62 / 0.58); flag recall 0.57 / 0.67 (needs 0.8) ([write-up](docs/ripple-map-v1-1.md#results-2-dec-2026)) |
| Gymnasium/PettingZoo environment API, metrics, leaderboard format | benchmark | v0.1 done: `RippleEnv`, `RippleParallelEnv`, scoring with storage guardrail, baseline rows ([format](docs/benchmark-format.md)) |

## Work done ahead of its phase

S3–S5 (optimal metering, MPC, plan tracking) are Phase 3 (L4 supervisor)
questions on one corridor. Kept because they grew engine features Phase 3
needs, showed the capacity drop changes the best strategy, and (S5) showed
that with real ramp storage, metering alone gets about 10% over ALINEA: the
rest of the headroom needs other levers. Closed 30 Nov 2026. Do not extend
this thread further in Phase 1 without the project lead's say-so.

**E4 and E6, 24 Dec 2026** (Phase 3, L4 and L5; the project lead asked for work
not to stop at Phase 2). A supervisor over the world model, a learned local rule
and four single-lever baselines (three tuned) on nine held-out districts, 144 days, on
UNsim and on UXsim ([write-up](docs/e4-supervisor.md)). On UNsim -28% total time
(best single lever -17%), no day harmed; on UXsim -6%, 20 of 144 days harmed.
The median day gains 1 to 2%. Its plans add no clear gain over its own local
rule, which harmed 3 and 10 days. The max-pressure study and the SUMO alignment
that were to come before E4 have not been done. Still open for Phase 3:
max-pressure tuning, signals on route-choice districts, route-choice alignment
with SUMO, SUMO verification of plans, and any contact with measured traffic.

**What the local rule learned, 24 Dec 2026** (Phase 3, L4; started on the
project lead's word after the overnight report). On UNsim one readable number gives half to 70%
of the learned rule's gain, but which one hangs on the drivers: avoid the
full street if few of them look again, the street that leads into it if all do.
On UXsim no one-number rule holds up. The simulators' drivers all switch routes at once every five
minutes; with 30% of them looking again the E4 rule's gain falls from 16% to
10% on UNsim and from 8% to 3% on UXsim. A rule trained with mixed drivers
holds 12 to 16% on UNsim, and gains nothing more on UXsim. Plans still add no clear gain over
their rule on held-out cities ([write-up](docs/rule-study.md)). Gains that work through
drivers' routes should from now on be reported with at least two shares of
drivers who look again (proposed as a rule; the project lead decides).

## Rules before every new step

1. **Name it:** which phase, which layer (L0–L6), which checklist row above.
2. **If it is not on the current phase's checklist, stop and ask the project lead**
   before starting. "The last result's next step" is not a reason on its own.
3. **Report scoped:** what I'm doing, which component, how it fits the
   trajectory; numbers after, as evidence.
4. Literature first; results only from experiments; never invent data.
5. When a step closes: update this file, the tracker, and the update log.
6. Knowledge found in conversation (literature, landscape, design reasons)
   goes into a document, not only into chat.
7. At each phase exit, re-check the existing-solutions table (roadmap
   section 6) for new neighbours.
8. **Metering and other merge-dependent gains are reported with their
   sensitivity to the merge priority** (at least 0.75, 0.85 and 0.95) until
   the priority is calibrated from field data (E2b diagnosis; project lead,
   1 Dec 2026).
