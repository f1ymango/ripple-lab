# Ripple after the alpha: scope, methodology and roadmap

**Status:** working direction for Phase 0, agreed 28 Nov 2026 after discussion
(decisions in section 10). Revise as the Phase 0 experiments report.
**Refined 24 Dec 2026** after E3, E4 and the rule study: what the learning is
for ([section 3](#what-the-learning-is-for-24-dec-2026)). Passages changed for it are dated.
**Phase:** this describes a possible *next* Ripple phase. It does not change any
claim made by the [2026 alpha](https://github.com/f1ymango/ripple/blob/main/PROJECT_STATUS.md) or its
[judge-facing snapshot](https://github.com/f1ymango/ripple/tree/judge-facing-2026-10-18).
**Companion:** the post-competition audit in
[`reports/Ripple runtime routing foundations.md`](https://github.com/f1ymango/ripple/blob/main/reports/Ripple%20runtime%20routing%20foundations.md)
(25 Oct 2026) lists what the alpha did and did not prove. This document builds
on it and widens the aim back to the original initiative.

---

## Summary

> **What Ripple is for** (project lead, 24 Dec 2026). Ripple should improve
> traffic *because it understands* traffic: if you know how it flows, you have a
> better chance of improving the flow. Predicting traffic is a means. A
> model that predicts well and improves nothing is not Ripple, and neither is a
> controller that works by reflex without knowing why.

Ripple started from one question: *if you change a road — close it, slow it,
retime its lights — what happens to the whole network?* Sometimes the obvious
change helps. Sometimes it moves the jam elsewhere, or makes everyone slower
(Braess's paradox). Under competition time pressure the project narrowed into
a single-corridor incident co-pilot with a language model in the middle. The
next phase can return to the original aim without a deadline.

The proposal in one paragraph:

> Build **Ripple Lab**, an open-source system for **network-wide, multi-lever,
> behaviour-aware traffic control**. It pairs a fast physics engine (conservation
> of vehicles, queues and spillback) with a **learned world model** trained on
> many simulated networks, and uses them for two things: a **ripple map** that
> shows where a change to any control lever would spread across the network —
> including counter-intuitive effects — and a **hierarchical controller** that
> combines proven local feedback loops with a network-level supervisor. It is
> developed simulation-first on an open benchmark, assuming full observability
> and control, and then bridged to real data (starting with Hong Kong) by
> relaxing those assumptions one at a time.

Six ideas carry most of the weight (the sixth added 24 Dec 2026):

1. **Traffic is not unmodellable; it is unpredictable at fine scale and lawful
   at coarse scale.** Control should lean on the lawful layer (conservation,
   queues, network-level flow relationships) and on fast feedback, not on long,
   detailed forecasts.
2. **The original "unsupervised" idea was right in spirit.** Learning the
   dynamics needs no labels (the future is the label), and learning a control
   policy needs only an objective. What is scarce is *interventional* data —
   what happens when you actually change something — and that is exactly what
   the simulator supplies. The simulator is the physics engine the model sits on,
   as originally intended, not the predictor.
3. **The "ripple" is a computable quantity.** For each lever, it is the change in
   network cost and its spatial–temporal footprint, measured twice: with routes
   held fixed and after drivers re-route. When those two disagree in sign or
   location, the system has found a counter-intuitive effect.
4. **Generality is measured, not declared:** train and tune on some networks,
   test on unseen ones, and publish the benchmark.
5. **Generative AI is a tool at the edges** (reading incident notices,
   explaining decisions, answering what-if questions), not the engine.
6. **Understanding is judged by the flow it improves.** Physics states the rules
   we are sure of. Learning finds what they leave open, by watching. Whether it
   has understood is measured by giving the same controller the learned
   understanding, a wrong one, and the truth, and comparing the traffic that
   results. Prediction error alone never settles it.

---

## 1. Back to the initiative: the problem, stated precisely

### 1.1 The control problem

A road network is a graph of links and junctions. On it:

- **Demand** — trips between origins and destinations, varying by time of day
  and day of week, not fully observed.
- **Behaviour** — drivers choose routes (and sometimes departure times and
  modes) in response to conditions and to information, including navigation
  apps. Behaviour reacts to control.
- **Levers** — what a traffic authority can set:
  - signal timing (splits, cycle, offsets, phase order);
  - speed limits, including variable speed limits;
  - lane allocation (lane closures, reversible lanes, hard-shoulder running,
    bus lanes);
  - access control (ramp metering, gating at area boundaries, turn bans,
    closures and one-way designations);
  - information (variable message signs, targeted advice, routing shares
    issued through fleets or apps);
  - optionally, pricing.
- **Objective** — what "efficient" means: total person-delay (buses count by
  occupancy), travel-time reliability, throughput, and guardrails for safety,
  emergency access, protected streets, emissions and fairness (no group bears
  disproportionate delay).

Ripple's task is to choose lever settings over time that improve the objective
while respecting constraints, in two regimes:

- **Recurrent:** "ABC area, Sunday afternoon" — a known demand pattern; find
  good settings and keep adjusting them in real time.
- **Non-recurrent:** an incident, roadworks or event — respond quickly to limit
  the impact, and recover cleanly.

### 1.2 The ripple question

The Veritasium-inspired question generalises to:

> For every lever *i* the authority controls, right now, what is the effect on
> network cost *J* of changing it — and where and when does that effect land?

Formally this is the sensitivity of *J* to lever *u<sub>i</sub>*, evaluated
*after* behaviour responds. Braess's paradox is the case where closing a link
(reducing its capacity) lowers *J*. A cascade is the case where a local
improvement raises delay on distant links. Making this sensitivity visible and
trustworthy is Ripple's distinctive contribution; optimising over it is the
second.

### 1.3 What "efficiency" means here

"Maximise efficiency" covers three problems with different mechanisms and
levers:

| | Problem | Mechanism | Main levers |
|---|---|---|---|
| **A. Don't break the road** | A road at its limit suddenly carries fewer vehicles | Past a critical density flow collapses (capacity drop) and queues block upstream junctions | Ramp metering, gating, variable speed limits, lane control |
| **B. Spread the load** | Drivers each take their own fastest route and the total is worse | User equilibrium differs from the system optimum | Signals, closures, turn bans, route advice |
| **C. Absorb shocks** | An incident's impact lasts long after it clears | Slow response, spreading queues, slow recovery | All of the above, applied quickly |

What the three share is that the network reacts to every change. Ripple's
target is therefore the network's **response function**, and its mission:

> **Know what any change does to the whole network after people react, and
> use that to keep the whole network moving.**

The score is measurable: total person-hours lost to congestion in a defined
area and time window (recurrent case), or the extra person-hours caused by an
incident plus time to recovery (incident case), with no group of travellers
made much worse off and protected streets and emergency routes kept clear.

**First focus: A and C.** They have well-documented headroom (metering and
speed control can prevent breakdown; faster response shrinks incident impact).
B, where Braess effects live, follows once route-choice response is validated.

### 1.4 Scope of the next phase

| In scope | Later | Not in scope |
|---|---|---|
| Open-source engine, benchmark and reference controllers | Live operational deployment with a partner | Direct actuation of real infrastructure by Ripple |
| Multi-lever control with route-choice response | Departure-time and mode-choice response | A consumer navigation app |
| Ripple map (sensitivity and cascade analysis) | Pricing as a lever | City-scale real-time control before validation |
| Incident response and recurrent optimisation in simulation | Crowd and pedestrian adapter (section 8) | Claims of real-road savings without field evidence |
| Hong Kong real-data track (validation of predictions) | Other cities' data tracks | LLM-generated traffic numbers |

**The full-observability, full-control assumption** is kept, deliberately, for
the research core. It is turned into a dial rather than a hidden premise: every
benchmark scenario runs in an *oracle* setting (full state, all levers) and a
*realistic* setting (detector-only observations, the levers an authority
actually has). The gap between them is the *value of information and
control*, which is itself a useful finding for cities deciding what to install.

---

## 2. Why it looked impossible, and what is actually hard

### 2.1 What is *not* the obstacle

Traffic has well-established physical structure:

- **Conservation:** vehicles are not created or destroyed between junctions.
- **Fundamental diagram:** flow, density and speed on a link are related, with a
  capacity and a congested branch. The kinematic-wave model (Lighthill–Whitham–
  Richards) and its discrete form, the **cell transmission model**
  (Daganzo, 1994), reproduce queue formation, spillback and discharge.
- **Network-level regularity:** the **macroscopic fundamental diagram**
  (Geroliminis & Daganzo, 2008) shows that a well-chosen urban region has a
  low-scatter relationship between how many vehicles it holds and how many trips
  it completes. That relationship is what perimeter (gating) control exploits.
- **Controllers with guarantees:** **max-pressure** signal control (Varaiya,
  2013) maximises network throughput using only local queue measurements and no
  demand knowledge. **ALINEA** ramp metering (Papageorgiou et al., 1991) is a
  simple feedback law with decades of field use.

So the system is not lawless. Individual vehicles and stop-and-go waves are
highly sensitive to small disturbances, and congestion has
**metastable** behaviour near capacity (flow breaks down and does not recover at
the same point — the capacity drop). Fine-grained, long-horizon prediction is
therefore unreliable. Aggregates, short horizons and feedback are not.

### 2.2 What *is* hard

1. **Partial observability.** Demand (who wants to go where) is mostly unseen;
   detectors cover major roads only (see the audit, §3.3).
2. **Endogenous behaviour.** The controller changes the system it observes.
   Closing a road changes routes; navigation apps amplify this within minutes.
   This is where adverse effects come from.
3. **Instability near capacity.** The settings that matter most are exactly where
   prediction error grows fastest.
4. **A large, mixed control space across time scales** — seconds (signal
   phases), minutes (metering, speed limits, advice), hours (closures, lane
   designations).
5. **No interventional data in reality.** Historical sensor data records what
   happened under the controls that were in place. It rarely shows what would
   have happened under different controls. A model trained only on passive data
   can forecast well and still be wrong about the effect of an intervention.

### 2.3 Consequences for method

- Prefer **closed-loop control with short-horizon prediction** over open-loop
  long forecasts. Re-plan often; let feedback absorb error.
- Represent uncertainty with **ensembles** (demand, incident duration, driver
  compliance, re-routing rate), and choose actions that are good across them.
- Get interventional data from **simulation** (unlimited, approximate) and from
  **natural experiments** in reality — incidents, roadworks and closures already
  in the Hong Kong archive are unplanned interventions with observed outcomes.
- Model **route choice explicitly**; without it, no system can detect a Braess
  effect.

---

## 3. Revisiting the original learning idea

The original plan was to train an unsupervised model across many networks so it
could learn relationships that are too convoluted to write down, because no one
could define the labels. Splitting "learning" into its three parts shows which
labels are actually missing:

| Learning problem | What supervises it | Are labels missing? |
|---|---|---|
| **Dynamics** — predict the next network state from the current state and controls | The future state itself (self-supervised) | No |
| **Control** — choose levers that improve the objective | The objective (reward), via optimisation or reinforcement learning | No |
| **Real causal effect** of an intervention | Observed outcomes after real interventions | **Yes — this is the scarce part** |

So the instinct was sound: neither dynamics nor control needs hand labels. The
practical version is a **world model** (self-supervised dynamics model) plus
**model-based control**, trained on large volumes of simulated, randomised
interventions across many networks — the simulator acting as the physics engine
the model sits on, which was the original intent for the simulation twin.
Real-world data then calibrates and tests it; it cannot train the intervention
effects alone.

Two design rules follow:

- **Physics in the architecture, not only in the data.** The learned model
  should predict flows between cells and update counts by conservation, so it
  cannot invent or lose vehicles, and its errors stay physically interpretable.
  Learning concentrates on the parts physics leaves open: capacities under
  different conditions, turning and route-choice behaviour, discharge after an
  incident.
- **Learn across many networks.** A graph neural network operating on the road
  graph is size- and shape-agnostic. Training on hundreds of real and synthetic
  networks, and testing on unseen ones, is how "general" becomes a measured
  property.

### What the learning is for (24 Dec 2026)

Agreed with the project lead after the first world model and supervisor had
run. It sharpens the plan above and does not replace it.

**What happened.** E3's world model met its accuracy tests with no learned
part ([results](e3-world-model.md#6-results-24-dec-2026-held-out-cities-run-once)).
Its truth was UNsim, whose rules the physics core shares; the median error in J was
0.07%, so there was next to nothing left to learn. That says nothing against
learning. It says the test hid nothing. The learning that did pay, E4's local
rule, is a reflex: it turns eight measurements into route advice and holds no
picture of what follows. And plans, which do use such a picture, added no clear gain
to it ([E4](e4-supervisor.md), [rule study](rule-study.md)).

**The principle.** Understanding here means a working belief about how *this*
city reacts (who re-routes, who follows advice, what a jam does to a road)
that is good enough to foresee what an action will do. Three demands follow:

1. **It is learned by watching.** What we are sure of (vehicles are conserved,
   queues take space) stays built in. What differs from city to city and day
   to day is inferred from its traffic, and nobody hands it over.
2. **It must change what the controller does, for the better.** The proof is
   better flow than the same controller gets with a wrong belief, and better
   flow than the reflex gets.
3. **It must have been able to fail.** The worlds it learns from differ in
   things it is not told. Where everything is already written into the physics,
   a good score is not evidence of learning.

**An analogy, and its limits.** A language model is trained to predict the next
word, and over enough varied text that exercise builds far more than guessing.
Three things carry over: *variety* is what builds understanding (many worlds
that behave differently, not only many street maps); a trained model then
infers from recent context which kind of world it is in, without retraining;
and training towards a goal comes on top of prediction. Two do not. Passive
records seldom show what an intervention does, so interventions have to come from
the simulator (section 2.2, point 5). And that this works for language does not
show that it works for traffic, so it is a hypothesis to be tested.

**Order of work.** First show that the method works. Breadth (other simulators,
measured traffic, adapting on duty) follows once the right form of model is
known. One piece of breadth stays in the proof from the start: cities the model
has never seen, because without them learning cannot be told from memorising.

**Where generative AI fits.** The 2026 brief required GenAI, and the alpha used
it as the plan generator. That made the plan space small (three hand-shaped
plans) and the planning step hard to validate. In the next phase:

- **Keep:** reading bilingual incident notices into structured events (with
  abstention when unclear), explaining recommendations in operator language,
  translating natural-language what-if questions into scenario edits.
- **Replace:** plan generation by optimisation over levers.
- **Keep the rule:** the language model never produces a number the engine can
  compute.

### The final shape: a base others adapt (25 Dec 2026)

Set by the project lead: Ripple should end as something any system builder can
take and adapt to their own city and system, so that nobody starts from zero.
"Universal" then does not mean one fixed answer for every city. It means one
way of learning any city.

| The same everywhere | Different in each city |
|---|---|
| The physics we are sure of, the way of learning by watching, the planner, the checks | The road map, the measurements, the levers that exist, and the belief learned from them |

**Why it has to adapt.** In the rehearsal of E7's step 3, a planner acting on
what it had learned in the *wrong* city saved 3.9% against no control. With what
it had learned in the right city it saved 31.9%, and with the usual belief 20.8%
([section 15](understanding-plan.md#15-step-3-rehearsed-on-used-days-an-exploration);
used days, one simulator, no pass claimed).

**What this asks for, and is not shown yet:**

1. **Little and ordinary data.** Today the learner watches 24 whole days, sees the
   vehicles on every link, and those days contain random trials of advice, gates
   and speed limits. A real city measures fewer roads and may not allow trials.
   E6 asks which data matter. Learning from ordinary days alone, without trials, is
   what the project lead would most like to see. In practice cities it was not enough
   by itself; ordinary days followed by learning on duty were
   ([ordinary days](ordinary-days.md#6-result-25-dec-2026-1718)).
2. **Rules we did not write.** So far the watched cities follow the same basic
   rules as Ripple's own physics. Another simulator comes first, then measured
   traffic (E5).
3. **Parts that can be swapped.** Map, measurements and levers need documented
   formats, and a builder must be able to replace one part without touching the
   others.
4. **A real saving in effort.** That adapting Ripple is quicker than building a
   system for one city is the claim, not a finding. E8 (section 5) tests it.

**Order (project lead, 25 Dec 2026).** First prove the learning, then test on real
traffic, and only then bring machine learning back in, so that experience from many
cities carries over to the next one: shared core weights that others build on.

---

## 4. Methodology: the Ripple stack

```mermaid
flowchart TB
    subgraph Inputs
        O["Observations<br/>(oracle or realistic)"]
        E["Events<br/>(incidents, works, closures)"]
    end
    subgraph Core
        S["L1 State estimation<br/>queues, demand, confidence"]
        W["L2 World model<br/>physics engine + learned surrogate"]
        R["L3 Ripple map<br/>lever sensitivity and cascade footprint"]
        C["L4 Network supervisor<br/>minutes: MPC / learned policy"]
        L["L0 Local loops<br/>seconds: max-pressure, ALINEA, VSL"]
        V["L5 Verify and decide<br/>high-fidelity check, robust choice, HOLD"]
    end
    H["L6 Operator interface<br/>LLM reads events and explains"]

    O --> S
    E --> H --> S
    S --> W --> R --> C
    W --> C
    C --> V --> H
    V -->|approved targets| L
    L -->|measured outcome| O
```

### L0 — Physics substrate and local loops

**Multi-fidelity engines** behind one scenario interface:

| Fidelity | Example | Speed | Use |
|---|---|---|---|
| Macroscopic | Cell/link transmission model, written for vectorised (GPU) and differentiable execution | Many thousands of rollouts per minute | Search, sensitivity, training data |
| Mesoscopic | UXsim (open-source Python) or equivalent | Seconds per run | Cross-checks, route-choice dynamics |
| Microscopic | SUMO | Minutes per run | Final verification, lane-level effects, comparison with the alpha |

Every scenario runs on more than one engine during development; disagreement
between engines is a measured quantity, not a surprise.

**Local loops** run at signal-phase time scale and are the safe default:
max-pressure (or actuated control) at junctions, ALINEA-style ramp metering,
feedback variable speed limits. They work without a network model and keep the
system stable if the supervisor fails.

### L1 — State estimation

In the oracle setting the state is given. In the realistic setting, estimate
queues and demand from detectors and events with data assimilation (ensemble
Kalman or particle filters on the macroscopic model are established methods),
and carry a confidence for each estimate. Keep the audit's **flow ledger**:
every vehicle is measured, inferred or assumed, and labelled as such.

### L2 — World model

A conservation-structured graph neural network trained to predict link states
and costs over a short horizon (15–60 minutes) given the current state, demand
estimate and lever settings. Training data: randomised rollouts from the
macroscopic and mesoscopic engines over many networks, demand patterns,
incidents and lever settings. Outputs include uncertainty (ensemble or
distributional heads). Its job is speed: evaluate thousands of candidate
settings per decision and provide gradients for the ripple map.

*Refined 24 Dec 2026:* speed and accuracy are what it needs, not what it is for. Its
physics core exists and is not learned. Its learned part should carry the
**belief about this city's behaviour**, inferred from what has been seen so
far, and is judged by the control it makes possible (E7).

### L3 — Ripple map

For each lever *i*, perturb it and measure:

- **ΔJ** — the change in network cost;
- **footprint** — the links and times where delay rises or falls beyond a
  threshold, with reach (distance) and lag (time to arrive);
- computed in **two modes**: *instant* (routes held fixed) and *adapted*
  (routes re-equilibrate, with a configurable share of drivers re-routing).

Flag a lever as **counter-intuitive** when the instant and adapted effects
differ in sign, or when most of the adapted effect lands outside the area the
lever was meant to help. This is the general form of "will closing this road
cause a jam?".

Computation: screen all levers with gradients or cheap perturbations on the
fast engines, then confirm the top candidates with ensembles on the
higher-fidelity engine. The ripple map is itself evaluated: sign accuracy and
rank correlation against brute-force high-fidelity perturbation.

Prior work supports the premise: Youn, Gastner and Jeong (2008) estimated the
price of anarchy in Boston, London and New York road networks and identified
specific streets whose closure would reduce travel time under equilibrium.

### L4 — Network supervisor

Every few minutes, choose targets and parameters for the local loops and the
slower levers: junction weights or split bounds, perimeter inflow targets,
speed-limit ranges, metering rates, lane designations, closures, advice shares.

- **Baseline method:** model predictive control over the world model, with
  explicit constraints (protected streets, emergency routes, maximum change per
  step).
- **Contender:** reinforcement-learning policies trained in simulation, and
  policies distilled from MPC for speed. They compete on the benchmark; neither
  is assumed to win.

*Refined 24 Dec 2026:* a policy that wins by reflex is a rival to beat and a safe
fallback, not the aim. Reports say which part of a gain comes from the reflex
and which from planning on an understanding of the city.

### L5 — Verify and decide

Before anything is recommended:

- run the top candidates and a do-nothing baseline on the high-fidelity engine
  across an uncertainty ensemble;
- choose by a risk-aware rule (expected benefit plus a penalty on the bad tail,
  e.g. CVaR), and enforce guardrails;
- **HOLD** when candidates do not separate beyond the error bound or when the
  baseline replay fails physical validity checks — generalising the alpha's
  most valuable behaviour.

### L6 — Operator interface

Incident reader (from the alpha), ripple-map visualisation, recommendation with
its evidence, natural-language what-if, approval and audit log. Ripple
recommends; people approve.

### Evaluation metrics

| Family | Metrics |
|---|---|
| Efficiency | total person-delay, throughput, vehicle-hours travelled |
| Reliability | 95th-percentile travel time, recovery time after an incident |
| Network health | spillback events, gridlock, queue length, time at capacity-drop |
| Fairness and safety | worst-affected origin–destination delay, load on protected streets, emergency access time |
| Robustness | performance across seeds, demand, compliance and re-routing rate; tail (CVaR) |
| Ripple map quality | sign accuracy, rank correlation, footprint overlap vs high-fidelity truth |
| Practicality | decision latency, compute cost, observability needed |
| Honesty | unfinished trips, entry waiting and terminal queue reported separately (audit §3.5) |

---

## 5. Experiments that decide the direction

Each experiment has a result that would change the plan.

| # | Question | Method | If the answer is no |
|---|---|---|---|
| **E0** | Can the ripple map find Braess's paradox where we know it exists? | Canonical Braess network and the classic textbook variants; detect the harmful link automatically | Fix the method before anything else |
| **E1** | Is there meaningful headroom for A and C? | On a motorway section with ramps, compare feedback metering and speed control against no control, with and without an incident, in a dynamic model with capacity drop; later, user-equilibrium vs system-optimal cost on test networks for B | Narrow to the levers and regimes with demonstrated headroom |
| **E2** | Do the fast engines agree with SUMO enough to search with? | Cross-engine comparison with tolerances declared in advance | Use the fast engines only for screening and keep SUMO in the loop |
| **E3** | Does a world model trained on many networks predict unseen ones? | Hold out whole cities, not just seeds | Fall back to per-network calibration; generality becomes a calibration pipeline rather than a single model |
| **E4** | Does the network supervisor beat the best single-lever controller? | Benchmark, held-out networks, oracle and realistic observability | Ship the ripple map and local controllers; drop network-level claims until fixed |
| **E5** | Do ripple predictions match reality? | Natural experiments: Hong Kong roadworks, closures and incidents with detector data before and after | Calibrate behaviour models; report the gap honestly |
| **E6** | What is the value of information? | Same controllers, oracle vs realistic observations, with sensor sets added one at a time | Reveals what data a city must collect for Ripple to help |
| **E7** (*steps 1 and 1b, 24 and 25 Dec 2026: not passed; with the planner repaired, near a jam: passed; step 2, learning by watching: not passed, 3 of 4 conditions; step 3: explored on used days only*) | Does understanding a city's behaviour, learned by watching it, improve its flow? | The same planner with the truth, a learned belief and a wrong one, and the reflex, in worlds that differ in what is hidden ([plan](understanding-plan.md)) | If the truth does not help, rework the planner first. If only the learned belief fails, rework the model |
| **E8** (*added 25 Dec 2026, not designed in detail, not run*) | How close does an adapted Ripple come to a model specialists tuned for one city, and at what share of the effort? | [Outline below](#e8-against-a-model-tuned-for-one-city) | Drop the claim that Ripple saves effort. Offer it as a starting point for specialists' own calibration, or for cities that have no model |

E0 and E1 are cheap and should come first. If E1 shows little headroom, the
project learns that early and focuses accordingly.

### E8: against a model tuned for one city

Requested by the project lead on 25 Dec 2026. It asks whether a general model
that adapts itself is worth having next to the bespoke systems of large
engineering firms.

- **Compared, for the same city:** (a) a model with textbook settings, not
  calibrated; (b) Ripple, adapted by its own learning; (c) a model calibrated for
  that city by specialists with established methods. The same days, the same
  levers and the same planner act on each, so that only the understanding differs.
- **Measured:** how well each foresees traffic on days nobody used; the total time
  the planner saves with it; the days it makes worse; and the effort: working
  hours, days of data, sensors and computing time.
- **A fair opponent.** We must not build a weak one ourselves. Preferred: a
  published, calibrated model, or one calibrated by someone outside the project
  who is given enough time. If neither can be had, that limits the result and
  has to be stated with it.
- **What counts as close, and as little effort,** is fixed in a write-up before
  anything runs, after a review of how such models are calibrated and what it costs.
- **When:** after E7 has passed, after learning has worked in a simulator whose rules
  we did not write, and after E5. A rehearsal in simulation may come earlier, but
  does not answer the question.
- **What it cannot show:** that Ripple replaces a firm. Installing sensors, running
  a control room, support and liability are outside it.

---

## 6. Existing solutions and their gaps

| Category | Examples | Strength | Gap relevant to Ripple |
|---|---|---|---|
| Adaptive signal control | SCOOT, SCATS, ACS Lite, InSync, Surtrac | Decades of field deployment; real-time local optimisation | Mostly junction- or arterial-scale and signals-only; little reasoning about network-wide route response; proprietary |
| Data-driven signal retiming | Google Project Green Light | Large scale without new hardware | Offline suggestions to engineers; signals only; closed |
| Freeway management | ALINEA/HERO ramp metering, variable speed limits, lane control | Strong theory and proven gains | Usually one lever on one corridor; weak coordination with surface streets |
| Integrated corridor management decision support | Dallas US-75, San Diego I-15, Tennessee I-24 AI-DSS; commercial online simulation (e.g. Aimsun Live) | Closest to Ripple: evaluates response plans with a live model | Expensive, bespoke calibration, pre-defined plan libraries, multi-year deployment (the 2026 brief cites USD 4–75M over ten years) |
| Real-time dynamic traffic assignment research | DynaMIT, DYNASMART | Estimation and prediction with route-choice behaviour | Heavy, ageing, not open or easy to extend |
| Navigation apps | Google Maps, Waze, Apple Maps | Ubiquitous data and delivery | Optimise each driver separately; can cause the spillover Ripple aims to prevent; not accountable for the network |
| City-scale data platforms | Alibaba City Brain (Hangzhou and other cities) | Citywide data fusion; real-time signal adjustment at scale | Built per city; signal-focused; reported gains (e.g. +15% speed in Xiaoshan) come from the vendor and press, not independent evaluation; closed |
| Learned traffic forecasting | DCRNN, Graph WaveNet; foundation models OpenCity (2024) and UrbanFM (2026, 100+ cities, zero-shot to unseen cities) | Strong short-term prediction; cross-city generality now shown for forecasting | Trained on passive data; cannot answer intervention what-ifs; no control |
| Transportation world model (concept) | Yu, Jiang, Qu and Li (2026), perspective paper | Closest conceptual neighbour to L2: state plus control actions (signals, route guidance, lane closures) to future states, for what-if analysis and control | Nothing built or tested. Learns end to end from historical data and explicitly abandons simulation, so it does not address how a model learns the effect of interventions that history rarely contains. No physics constraints, no explicit driver re-routing, no cross-network test, no benchmark, no uncertainty |
| RL signal control research and benchmarks | CoLight, PressLight, MPLight; CityFlow, LibSignal, RESCO, sumo-rl, LightSim (2026), Sim2Signal (2026) | Open and fast to iterate | Signals only; mostly synthetic demand; few incidents; route choice rarely responds |
| Universal (transferable) signal policies | TransferLight (2024), Unicorn (2025), CROSS (2026), composite max-pressure RL (2026: +2.4% delay zero-shot on an unseen city) | One policy for many networks; zero-shot transfer to unseen networks now demonstrated | Signals only; routes mostly fixed; no other levers; no ripple view |
| Learned intervention evaluators | Graph-learning evaluator of incident response strategies, I-4 Orlando (GCN-LSTM trained on mesoscopic simulation); GNN-MPC for signals under incidents (2026) | Learn intervention effects from simulation, as Ripple's L2 does; fast enough for real-time ranking of responses | One corridor and one calibrated simulator, or signals only; no cross-network test or route response found |
| Network control theory | Max-pressure, MFD perimeter control | Guarantees and network-level view | Few deployments; not packaged as usable software |
| Open simulators | SUMO, MATSim, UXsim, CityFlow; JuPedSim and Vadere for pedestrians | Free, physically grounded | Engines, not decision systems |

The tools in each row are listed as examples to verify and expand in the Phase 0
literature survey; performance figures that vendors and papers report are not
reproduced here.

**Gaps Ripple targets:**

1. **No open system co-optimises several levers network-wide while modelling
   route response.** Commercial systems are mostly single-lever; research
   benchmarks mostly signals with fixed routes.
2. **No routine view of ripples.** Operators are not shown where a change will
   spread or whether it is counter-intuitive.
3. **No open benchmark for incident response and multi-lever control** with
   physical validity checks, behaviour response and held-out-network
   generalisation.
4. **Uncertainty is rarely explicit**, and few systems decline to recommend.
5. **Every deployment starts from scratch.** Bespoke calibration keeps
   integrated control out of reach for most cities and corridors.

**Landscape re-check (30 Nov 2026).** Generality is no longer hypothetical:
forecasting models now transfer zero-shot across cities, and single signal
policies transfer to unseen networks with small losses. A perspective paper
proposes a transportation world model with control actions as inputs (Yu et
al., 2026). What we did not find, in a non-exhaustive search, is the
combination Ripple targets: a model that answers *interventions* across
*several levers*, with *drivers re-routing*, trained across many networks and
tested on unseen ones, with physics and uncertainty built in. The main
methodological difference from Yu et al. is the data source: they learn from
passive history; Ripple learns intervention effects from a physics engine and
calibrates on real data (section 3). Re-check this table at each phase exit.

**Landscape re-check (2 Dec 2026, Phase 1 exit).** A non-exhaustive web
search; sources read as abstracts and summaries only. New neighbours:

- **LightSim** (Su and Deng, 2026, [arXiv 2602.21852](https://arxiv.org/abs/2602.21852)):
  a pure-Python cell transmission model simulator with Gymnasium and
  PettingZoo interfaces and seven built-in signal controllers, reported to
  preserve SUMO's controller rankings. The closest neighbour to Ripple Lab's
  benchmark tier. As far as found it is signals only (no ramp metering,
  closures or route choice seen); check its repository before Ripple Lab's
  public release, as a comparison or an adapter.
- **Sim2Signal** (2026, [arXiv 2609.01676](https://arxiv.org/abs/2609.01676)):
  a sim-to-real benchmark for learned signal control that splits the gap into
  observation, action, transition and reward. Signals only; relevant to the
  reality bridge (Phase 4).
- **GNN-MPC under incidents** (2026, [arXiv 2611.27435](https://arxiv.org/abs/2611.27435)):
  learned network dynamics inside model predictive signal control, with
  incident information when available; reported ahead of fixed-time and
  max-pressure. Close to L2 plus L4 in method; signals only, no route
  response found.
- **Graph-learning evaluator of incident response strategies**
  ([TRID 2704258](https://trid.trb.org/View/2704258)): a GCN-LSTM trained on
  mesoscopic simulation over incidents and responses (diversion, signal plan
  changes) on the I-4 corridor, Orlando; reported to rank the simulation's
  best response in its top three in 133 of 144 cases. The closest neighbour
  to Ripple's method (learn intervention effects from a simulator), on one
  corridor with one calibrated simulator; no cross-network test found.
- **Tennessee I-24 AI-based decision support** (TDOT ATCMTD final report, July
  2025): a deployed system recommending speed limits, lane control, message
  signs and signal actions to the operations centre, with field evaluation.
  A deployed example for the corridor-management row.

The gap holds in the same form: no system found combines several levers,
route response, training and testing across networks, physics and
uncertainty. Two things have moved: learning intervention effects from
simulation is now shown for one corridor and for signals, so Ripple's
distinct claim rests on several levers and transfer to unseen networks; and
LightSim overlaps Ripple Lab's benchmark for signals, so Ripple Lab's offer is
the multi-lever set (metering, closures, speed limits, signals) with route
choice and the capacity drop.

**Position.** Ripple should not compete with adaptive signal controllers at the
junction. It sits above them as a network supervisor and analysis layer, and
its first public product is an open laboratory: engine, benchmark, reference
controllers and ripple map that researchers and agencies can use and test.

---

## 7. What the 2026 alpha gives the new start

### Keep

| Asset | Value for the next phase |
|---|---|
| Principles (LLM never produces numbers; never invent data; seeded, logged, reproducible runs) | Become the project's charter unchanged |
| Hong Kong data loaders and [`docs/02-data.md`](https://github.com/f1ymango/ripple/blob/main/docs/02-data.md) feed quirks | Foundation of the real-data track |
| Incident Reader, schema and 100 hand-labelled STN messages | Event ingestion; the start of a natural-experiment catalogue (E5) |
| Aberdeen and Tuen Mun SUMO networks, observations and demand files | Real-data regression cases for the engines, clearly labelled as development cases |
| Evaluator design: paired comparisons, provenance, HOLD rule | Template for L5 |
| Calibration lessons and the audit's validity gates | Acceptance criteria for any real-data claim |
| Operator interview and console patterns | Input for L6, later |

### Adapt

- **Reader** → general event parser with explicit abstention and fresh held-out
  testing.
- **Ranking rule** → risk-aware decision layer with predeclared margins.
- **Console** → ripple-map and recommendation viewer once there is something
  validated to show.

### Retire as the core

- **LLM plan generation** — replaced by optimisation.
- **The P0/P1/P2 framing** — three plans is a comparison, not a search.
- **Corridor-only SUMO as the main engine** — 10–17 minutes per three-plan
  comparison in the saved runs (audit §3.4) rules out search; SUMO moves to
  verification.

### Lessons carried forward

1. Matching aggregate detector counts did not mean the queue physics was right;
   validation must check queue onset, speed, extent, recovery and discharge.
2. Simulation intervals across seeds of one incident are not evidence about
   reality.
3. A demand residual is an assumption, not a measurement.
4. The design was shaped by a requirement to use GenAI; this phase chooses
   methods by what the problem needs.

---

## 8. The crowd-control extension

The intuition holds at the level of mathematics: a building, station or venue is
a network of spaces with capacities (corridors, doors, stairs, gates), crowds
obey a pedestrian fundamental diagram, and the levers are similar in kind —
opening and closing gates, barriers and one-way flows, metering entry, staff
direction and signage. Queueing networks are the shared root, and "closing a
door to reduce total evacuation time" is a pedestrian Braess effect that has
been reported in simulation studies.

The differences are important:

- movement is two-dimensional, without lanes, with counter-flow and crossing
  streams;
- at high density, crowds develop pressure waves and turbulence with no road
  analogue;
- the main objective is **life safety** (density and pressure limits), with
  delay second;
- levers act on people, who respond to instructions differently from vehicles.

**Recommendation:** design Ripple's core abstractions (capacitated network,
levers, behaviour response, objective with hard safety constraints) so they are
not road-specific, but do not build the crowd adapter until the traffic core
passes E0–E4. Then demonstrate generality with one scenario — for example,
station or stadium egress in JuPedSim or Vadere — and treat any crowd-safety
recommendation as requiring a stricter human-in-the-loop standard than traffic.

---

## 9. Roadmap

Durations are indicative for one main developer working part-time, with
occasional help, and should be revised as Phase 0 reports.

### Tooling

Own the core; borrow the periphery. Deployment is out of scope, so tools are
chosen for readability and freedom to modify:

| Role | Choice |
|---|---|
| Static assignment and ripple scan (Phase 0) | Our own NumPy code in [`lab/`](../README.md) |
| Fast dynamic engine (core) | Phase 0: our own NumPy cell transmission corridor with capacity drop. Phase 1: **UNsim** (open, differentiable, JAX, route choice; found in the [tool survey](tool-survey.md), chosen after the [S1 spike](engine-spike-s1.md)), extended with capacity drop and levers; our NumPy corridor stays as the reference engine |
| Mesoscopic cross-check | UXsim |
| Microscopic verification | SUMO |
| Classic equilibrium checks | AequilibraE and the public TransportationNetworks test networks |
| Real networks | OSMnx |
| Learning | JAX, to match the engine so gradients flow through it (Flax and Optax; a JAX graph-network library to choose in Phase 2); Gymnasium/PettingZoo interface; CleanRL (has JAX variants) |
| Scenarios | JSON files following the [Ripple scenario specification](scenario-spec.md), built on GMNS |
| Classical controllers on SUMO | sumoITScontrol (ALINEA, HERO, METALINE, speed limits) |
| Workflow | pytest, Jupyter; MLflow and JuPedSim later |

Licences of each borrowed tool are to be checked before it becomes a
dependency.

### Repository

New work lives in [`lab/`](../README.md) with its own `pyproject.toml` and
environment, developed on short branches merged into `main` by pull request.
The alpha stays in `src/` and under its tag. Whether `lab/` moves to its own
repository is decided at the Phase 1 exit. *Decided 2 Dec 2026: it moves to
its own repository at public release.*

### Phase 0 — Charter and headroom (closed 29 Nov 2026)

- ~~Agree this scope~~ — done, section 10.
- ~~**E0** (Braess detection)~~ — passed 28 Nov 2026; see
  [the research log](research-log.md#e0-braess-detection).
- Data anchor survey — first pass in
  [`lab/docs/data-sources.md`](data-sources.md); recommends the
  Netherlands (NDW), which publishes matrix-sign (speed limit and lane) states.
- ~~Literature and tool survey~~ — done 29 Nov 2026
  ([`lab/docs/tool-survey.md`](tool-survey.md)). The gap in
  section 6 holds; UNsim, GMNS, sumoITScontrol and the I-24 speed-limit
  dataset are pieces to build on.
- ~~**Scenario specification**~~ — v0.1 done 29 Nov 2026
  ([`lab/docs/scenario-spec.md`](scenario-spec.md)), built on
  GMNS; the E0 and E1 scenarios are files that reproduce the experiments
  exactly.
- ~~Minimal dynamic engine and **E1**~~ — done 28 Nov 2026; see
  [the research log](research-log.md#e1-ramp-metering-headroom-problems-a-and-c).
  Local ALINEA metering saves about 4% of delay; the same peak without a
  capacity drop costs 2.6× less, so breakdown prevention is where the headroom
  is. **E1b** (done): an optimal-control lower bound confirms about 63% of
  delay is avoidable in principle; simple speed-limit feedback captures
  19–30%. **E1c** (tighter bound with capacity drop, predictive control,
  coordinated metering) moves to Phase 3. From E1b on, each experiment starts
  from a literature note in `lab/docs/`.
- Not done, moved to the Phase 4 track: confirm how much history the data
  anchor offers, and start an archiver if it is short.

**Exit:** met. E0 passed; E1 and E1b show headroom for A and C (about 63% of
delay avoidable in principle on the test corridor).

### Phase 1 — Ripple Lab v0.1: engine and benchmark (about 2–4 months)

- **First step: engine spike.** Load the E1 scenario into UNsim, compare with
  our corridor engine, and check what it lacks (capacity drop, signals,
  metering, speed limits). Then decide: build on UNsim (JAX) or write our own
  engine (PyTorch). *Done 29 Nov 2026 (S1): UNsim matches our engine without
  capacity drop and its gradients reach the optimal-control bound; capacity
  drop and per-step levers are missing. Recommendation: build on UNsim;
  decided 29 Nov 2026: build on UNsim (decision 6). See [`lab/docs/engine-spike-s1.md`](engine-spike-s1.md).*
- Vectorised, differentiable macroscopic engine with signals, metering, speed
  limits, lane capacity, closures and dynamic route choice.
- Adapters for the mesoscopic engine and SUMO under the same scenario spec.
- Scenario library: textbook networks, synthetic grids, OSM-built real
  districts, incident and event sets; Aberdeen and Tuen Mun as real-data cases.
- Reference controllers: fixed-time, actuated, max-pressure, ALINEA, feedback
  speed limits, perimeter control, static closure search.
- Ripple map v1 by perturbation (instant vs adapted).
- Gymnasium/PettingZoo-compatible environment API; published metrics and a
  leaderboard format.

**Exit:** E2 tolerances met; literature baselines reproduced in direction (e.g.
max-pressure ahead of fixed-time under congestion); ripple map matches SUMO
perturbation on the test set. Release publicly.

### Phase 2 — World model (about 3–6 months)

- Generate the rollout dataset across networks and randomised interventions.
- Train the conservation-structured graph model with uncertainty.
- Run **E3** on held-out cities; gradient-based ripple maps compared with
  perturbation.

**Exit:** surrogate error within declared tolerance on unseen networks and at
least two orders of magnitude faster than the mesoscopic engine.

### Phase 3 — Network supervisor and incident response (about 3–6 months)

- MPC supervisor over the world model, hierarchical with local loops; RL and
  distilled policies as contenders.
- Robust decision layer with HOLD; incident ingestion and explanation reused
  from the alpha.
- Run **E4** under oracle and realistic observability; run **E6**.

**Exit:** beats the best single-lever baseline on held-out networks without
guardrail violations, within a stated latency budget.

### Phase 4 — Reality bridge (starts in Phase 1, runs in parallel)

- Build the Hong Kong natural-experiment catalogue: incidents, roadworks and
  closures with detector data before, during and after.
- Run **E5**: do ripple predictions match observed spillover in sign and
  location?
- State estimation from real feeds; the audit's Gates 1–2 (truthful historical
  replay, live shadow mode).
- Approach potential partners (Transport Department, universities, fleet
  operators) only with E5 evidence in hand.
- After E5, run **E8**: an adapted Ripple against a model specialists tuned for
  one city. It is not part of this phase's exit.

**Exit:** a published, reproducible comparison of predicted and observed
ripples on held-out real events.

### Phase 5 — Extensions and pilot

- Crowd adapter demonstration (section 8).
- Shadow-mode pilot with a partner under the audit's Gates 2–3.
- Additional cities' data tracks contributed by the community.

### Publication and community

Release the benchmark and engine under the existing MIT licence (third-party
data keeps its own terms). Natural venues include datasets-and-benchmarks
tracks, IEEE ITSC, TRB and *Transportation Research Part C*. A public write-up
of E0/E1 early would be a useful first signal to collaborators.

---

## 10. Risks and open decisions

### Risks

| Risk | Mitigation |
|---|---|
| Simulation results do not transfer to reality | Real-data track from Phase 1; E5 before any real-world claim |
| Headroom is small in realistic networks | E1 first; focus on regimes where it exists |
| Scope creep (crowds, pricing, city scale) | Phase exits; extensions only after E0–E4 |
| Compute cost of training and ensembles | Vectorised macroscopic engine; screen-then-verify |
| Data access and licensing | Record rights per source; never substitute invented data |
| Volunteer bandwidth | Small phases with publishable outputs at each exit |

### Decisions (28 Nov 2026)

1. **Lab first.** Build the open engine, benchmark and ripple map; the
   operator co-pilot is a later application. Phase 0 secures the ground before
   specific tasks are committed.
2. **Repository:** `lab/` in this repository, short branches into `main`;
   revisit a separate repository at the Phase 1 exit.
3. **People:** one main developer; the 2026 Data member may help occasionally,
   in a different capacity from the competition.
4. **Real-data anchor:** the place with the best open infrastructure data, not
   the hardest terrain. First survey recommends the Netherlands (NDW), with
   California PeMS second; Hong Kong stays as a continuity case.
5. **First problems:** A and C — metering, speed limits, lane control and
   incident response. B (route spreading, Braess) follows once route choice is
   validated; E0 already exercises the ripple scan on it.
6. **Engine (29 Nov 2026):** build Phase 1 on UNsim (JAX), behind one
   adapter module, with our NumPy cell transmission model kept as the
   reference engine for tests. Ripple Lab moves from PyTorch to JAX. Evidence:
   the S1 spike ([`lab/docs/engine-spike-s1.md`](engine-spike-s1.md)).
7. **What the learning is for (24 Dec 2026):** understanding that improves the
   flow, not prediction for its own sake and not reflex alone; prove the method
   first, generalise after
   ([section 3](#what-the-learning-is-for-24-dec-2026)).
8. **The final shape (25 Dec 2026):** an adaptable base that system builders fit
   to their own city, not one fixed model for all
   ([section 3](#the-final-shape-a-base-others-adapt-25-dec-2026)); E8 compares it
   with a model tuned for one city.

---

## 11. Key references

- Braess, D. (1968). *Über ein Paradoxon aus der Verkehrsplanung.*
- Wardrop, J. G. (1952). Some theoretical aspects of road traffic research.
- Lighthill, M. J. & Whitham, G. B. (1955); Richards, P. I. (1956). Kinematic
  wave theory of traffic flow.
- Daganzo, C. F. (1994). The cell transmission model.
- Papageorgiou, M., Hadj-Salem, H. & Blosseville, J.-M. (1991). ALINEA: a local
  feedback control law for on-ramp metering.
- Geroliminis, N. & Daganzo, C. F. (2008). Existence of urban-scale macroscopic
  fundamental diagrams.
- Youn, H., Gastner, M. T. & Jeong, H. (2008). Price of anarchy in
  transportation networks: efficiency and optimality control. *Physical Review
  Letters.*
- Varaiya, P. (2013). Max pressure control of a network of signalized
  intersections.
- FHWA (2013). Dynamic traffic assignment guidance — data requirements and
  calibration (linked in the audit).
- Open tools: Eclipse SUMO, UXsim, MATSim, CityFlow, LibSignal, RESCO,
  JuPedSim, Vadere.
- Yu, H., Jiang, B., Qu, X. & Li, L. (2026). Primitives and world model for
  road transportation foundation models. *Communications in Transportation
  Research* 6(3), 9640042. [doi:10.26599/COMMTR.2026.9640042](https://doi.org/10.26599/COMMTR.2026.9640042).
- UrbanFM (2026), cross-city spatio-temporal foundation model:
  [arXiv 2602.20677](https://arxiv.org/abs/2602.20677). OpenCity (2024):
  [arXiv 2408.10269](https://arxiv.org/abs/2408.10269).
- Transferable signal control: TransferLight
  [arXiv 2412.09719](https://arxiv.org/abs/2412.09719); Unicorn
  [arXiv 2503.11488](https://arxiv.org/abs/2503.11488); CROSS
  [arXiv 2603.24930](https://arxiv.org/abs/2603.24930); composite
  max-pressure RL [arXiv 2610.31037](https://arxiv.org/abs/2610.31037).
- Alibaba City Brain: [vendor page](https://www.alibabacloud.com/ja/solutions/intelligence-brain/city).
