# Phase 2 plan and literature note: world model (L2) and E3

**Date:** 2 Dec 2026. **Phase 2, layer L2.** Checklist row "Phase 2 plan and
literature note". **Purpose:** record the literature behind the world model
(rule 4) and propose the Phase 2 plan, including the E3 design, the train /
held-out city split, the tolerances and the timing protocol. All of these are
to be fixed **before any data is generated or any model is trained**.

**Status (2 Dec 2026):** approved. The project lead accepted all six
proposals in [section 6](#6-decisions-for-the-project-lead)
([decision](#decision-2-dec-2026)). Nothing has been run. The numbers still
open (city list, scenario counts, T4's engine gap) are fixed in the E3
write-up before any training, as section 5 sets out.

Source labels:
- **(abstract)**: only the abstract and metadata were read in this session.
- **(summary)**: read through a model-extracted summary of the paper's HTML.
  Numbers must be checked against the paper's own tables before we quote them
  as reference values.
- **(snippet)**: known only from a search-result snippet. The page itself
  could not be retrieved.
- **(page)**: a project or package page (GitHub, PyPI) read directly.

## 1. What the roadmap asks

- **L2 (roadmap section 4):** a conservation-structured graph neural network
  that predicts link states and costs over 15–60 minutes, given the current
  state, the demand estimate and the lever settings. It is trained on
  randomised rollouts of the macroscopic and mesoscopic engines over many
  networks, demands, incidents and lever settings. It outputs uncertainty
  (ensemble or distributional heads). Its job is speed: evaluate thousands of
  candidate settings per decision, and provide gradients for the ripple map.
- **Design rules (roadmap section 3):**
  - Physics in the architecture: predict flows between cells and update counts
    by conservation, so the model cannot invent or lose vehicles.
  - Learn across many networks: test on unseen ones, so that "general" becomes
    a measured property.
- **E3 (roadmap section 5):** does a world model trained on many networks
  predict unseen ones? Hold out whole cities, not seeds. If not, fall back to
  per-network calibration.
- **Exit ([COMPASS](../COMPASS.md#phase-2-exit)):**
  1. Error within the declared tolerance on held-out cities.
  2. At least 100x faster than the mesoscopic engine (UXsim) by a declared
     timing protocol.

## 2. Literature

### 2.1 Learned simulators on graphs

- **Sanchez-Gonzalez et al. (2020), "Learning to Simulate Complex Physics with
  Graph Networks", ICML (abstract, summary):**
  - Architecture: "encode-process-decode". An encoder builds a latent graph
    from the state, a processor runs M rounds of learned message passing, and
    a decoder reads out the dynamics.
  - Trained on one-step targets, then rolled out. The inputs are corrupted with
    random-walk noise during training so that the training distribution is
    closer to what the model sees from its own predictions at rollout.
  - Generalises to far more particles and far longer rollouts than in
    training. The abstract says "at least an order of magnitude more
    particles". The summary reports a domain 32x larger, unrolled for 5,000
    steps.
  - Takeaway for us: the template for a one-step learned simulator rolled out
    over the horizon. Noise injection is the standard fix for rollout drift.
- **Bragone and Barreau (2026), "Learning Traffic Flow Dynamics with
  Stochastic Physics-Informed Neural Cellular Automata", arXiv 2610.09946
  (abstract, summary):**
  - Learns traffic cellular-automaton dynamics on a periodic single-lane road.
  - The physics-informed variant conserves vehicles **by construction**: an
    explicit position update, with no penalty term.
  - Compared with the unconstrained version:
    - in-distribution MAE drops by roughly 10–40x (NaSch 0.0022 → 0.00006;
      KKW-1 0.195 → 0.018; summary);
    - out-of-distribution road lengths and vehicle counts improve by about 10x
      (e.g. KKW-1, L = 50: MAE 0.42 → 0.04).
  - Takeaway: the closest published evidence that hard conservation helps
    exactly where E3 tests, out of distribution. Its setting is far smaller
    than ours: one ring road, no network, no levers.
- **Hoedt et al. (2021), "MC-LSTM: Mass-Conserving LSTM", ICML (abstract):**
  - Memory cells are mass accumulators.
  - Mass is redistributed by left-stochastic matrices, so the total is
    conserved exactly.
  - Applied to traffic forecasting among other tasks.
  - Takeaway: the same idea as ours. Outflows are a learned share of what is
    stored, so nothing is created or lost.
- **Soft versus hard conservation (search results only):**
  - Several traffic graph models add an LWR or node-conservation term to the
    loss as a penalty.
  - A gas-network GNN surrogate (arXiv 2607.13610, snippet) notes that
    learning local edge relations "does not guarantee global mass
    conservation", and enforces it with a projection layer.
  - We follow the roadmap: hard, by construction.

### 2.2 Traffic and transport policy surrogates

| Work | What it predicts | Generalisation tested | Reported accuracy and speed |
|---|---|---|---|
| Natterer, Engelhardt, Hörl and Bogenberger (2025), TRISTAN XII, arXiv 2501.11057 **(summary of full text)** | Change in car volume per road segment after 50% capacity reductions, one shot (no rollout), MATSim Paris (1% population, 10,000 scenarios) | Random held-out district combinations from the same city; no other policy type, no other city | R² 0.76 over all roads (0.92 on roads with the policy, 0.39 without); prediction "within 0.1 seconds" |
| Natterer, Rao, Basu, Fuchsgruber and Bogenberger, "Cross-City Generalization of Machine Learning Surrogates ...", SSRN 6265124 **(snippet; page returned 403)** | Same task, several small and mid-sized cities, GNN-Transformer | Few-shot fine-tuning on a target city | Few-shot beats training from scratch; transfer improves with the number and diversity of source cities. Zero-shot results unknown to us |
| Saroj, Myers and Niu (2026), arXiv 2609.14678 **(abstract)** | Route travel times under incidents, STGCN, one simulated Nashville network | 30 incident locations withheld | Relative MAE 9.67% overall, 6.45% during incidents, **13.62% at withheld locations**; about 53 ms on one CPU core |
| Scalese, Narayanan and Antoniou (2026), "GUIDED", arXiv 2607.19270 **(abstract)** | Static traffic assignment, heterogeneous graph attention | Several urban topologies; names a "spatial generalization gap" | No accuracy numbers in the abstract |

**Gap:** none of these rolls out a dynamic network model, conditioned on
lever settings and with conservation by construction, and tests it on whole
cities held out from training against tolerances declared in advance. That
combination is what E3 adds. The evidence that does exist points the same way
on two things:
- error grows away from the training distribution (Saroj et al.: 9.7% → 13.6%);
- transfer improves with more, and more diverse, source cities (Natterer et
  al., snippet).

### 2.3 Uncertainty

- **Deep ensembles** (an option the roadmap names) give epistemic spread
  cheaply, at K times the training and inference cost. Not read here; a
  standard method.
- **Conformal prediction for spatio-temporal traffic (search results only):**
  - CASTMGCN (arXiv 2408.13293);
  - adaptive conformal prediction in traffic GNNs (Patil et al., arXiv
    2509.12043 and 2603.16857);
  - STACI, which adds network topology to the conformal sets (arXiv
    2503.04981).
  - These calibrate intervals to a target coverage from held-out residuals.
  - None of the snippets compares conformal intervals with ensembles directly.
- **Proposed:** a small ensemble for the spread, then conformal calibration on
  **validation cities** (not training cities), so that the coverage claim is
  itself tested out of distribution in E3.

### 2.4 The mesoscopic reference: UXsim

From the README and the arXiv abstract (page):
- Model: mesoscopic Newell model on platoons ("deltan", e.g. 5 vehicles) with
  dynamic user-optimum-like route choice. MIT licence. Python ≥ 3.10.
- Speed, as stated: about 60,000 vehicles on a 10 km x 10 km grid over 2 hours
  in about 30 s on a desktop PC, or "less than 1 sec if optional C++ mode is
  used".
- No built-in batch or parallel runs are mentioned.
- **Consequence for the speed exit:** whether UXsim runs in Python or C++ mode
  changes the baseline by more than an order of magnitude. The timing protocol
  must use UXsim's fastest mode available on this machine, or the 100x would
  be bought cheaply.

### 2.5 JAX graph-network library (licence checked)

| Option | Status (page, 2 Dec 2026) | Licence |
|---|---|---|
| jraph (Google DeepMind) | **Archived 21 May 2025**, read-only; last PyPI release 0.0.6.dev0 (Aug 2022) | Apache-2.0 |
| Flax (Google) | Active; 0.12.x (2026); Python ≥ 3.12. Not a GNN library; its graph example uses jraph | Apache-2.0 |
| jax-geometric | One release, 0.0.1 (Jun 2026), one maintainer, 6.4 kB | Not shown |
| e3nn-jax, jraphx | Not checked (PyPI served a bot challenge) | — |

**Proposed:** take no GNN library as a dependency.
- Write our own message passing on **Flax NNX**, using `jax.ops.segment_sum`
  over edge index arrays. This is a few dozen lines, the same pattern jraph
  uses.
- Optimiser: **Optax**. Its licence is to be checked when it is added.
- Reasons:
  - jraph is archived, and the alternatives are too young.
  - The conservation step is ours to write anyway, since no library provides
    it.
  - It keeps one fewer pinned dependency next to UNsim's young API.

## 3. What the engine gives the model

- UNsim is a **link transmission model** (`ripple_lab/engine_unsim.py`). Its
  state is the cumulative inflow and outflow curves at each link's ends, and a
  link's sending and receiving flows depend on those curves one free-flow or
  backward-wave travel time ago.
- So the natural conserved state is the **vehicle count on each link**
  (inflow minus outflow), split by destination when route choice is on.
- The model then predicts, at each node, the **transfer flow on each
  movement** (incoming link → outgoing link) and the entry and exit flows over
  one step. Counts update as count + inflow − outflow.
- Because the LTM looks back in time, the input must carry a **short history**
  of each link's counts and boundary flows, not only the current counts.
- Transfer flows are bounded by construction:
  - non-negative;
  - an incoming link cannot send more than it holds;
  - an outgoing link cannot receive beyond its remaining storage.
  These bounds are what keep "vehicles neither created nor lost" true at every
  step, whatever the weights.

## 4. Proposed design

Each item is a proposal for the project lead; section 6 lists the ones that
need a decision.

### D1. Model

- One-step graph model on the road graph:
  - **nodes** = junctions; **edges** = links.
  - **edge features:** length, lanes, free speed, capacity, jam density,
    current lever settings (capacity factor from closures, speed limit, meter
    rate, signal green share), the merge priority, and the count history.
  - **boundary features:** demand entering at origins over the next step.
- An encode-process-decode stack (section 2.1) outputs bounded movement
  transfers, as in section 3. Counts are updated by conservation and the step
  is rolled out over the horizon.
- Link travel times and the network cost J (total time spent) come from the
  counts and flows, not from separate heads, so they stay consistent with
  them.
- Training uses noise injection on the history (section 2.1).
- **Known-answer tests before training (rule 7):**
  - K1: vehicles neither created nor lost over a rollout, for random weights.
  - K2: an empty network with zero demand stays empty.
  - K3: a closed link (capacity 0) carries no flow.
  - K4: a transfer never exceeds the sending count or the receiving storage.
  - K5: the model is invariant to relabelling nodes and links.

### D2. Truth engine

- **Proposed: UNsim** (with the capacity drop and dynamic route choice) is the
  truth for training and for the E3 accuracy test. Reasons:
  - It is the engine E2 found fit for search.
  - It is JAX, so the dataset can be generated in batches.
  - It is the engine the gradient ripple map (row 11) is compared with.
- **UXsim** has two roles:
  1. the speed reference for the exit;
  2. a cross-engine yardstick: on the held-out scenarios, the UNsim–UXsim
     disagreement is measured, and the surrogate's error is reported against
     it (see D5).
- **Conflict with the wording just approved:** the dataset row says "rollouts
  from the macroscopic (UNsim) and mesoscopic (UXsim) engines", as roadmap
  L2 does.
  - Training on both engines' rollouts mixes two different "truths" for the
    same input. It would need an engine indicator as an input, and E3's error
    would then mix model error with engine disagreement.
  - **Proposed:** UXsim rollouts are used for the yardstick and the timing,
    not as training targets. If agreed, the dataset row is reworded to match.
  - Alternative: train on both with an engine indicator.
- **The learned model inherits UNsim's behaviour,** including its
  route-choice dynamics, which are not yet aligned with SUMO (deferred to
  Phase 3), and its blind spots found in ripple map v1.1 (lanes on
  non-binding links, lane connections at diverges). E3 measures fidelity to
  UNsim, not to reality.

### D3. Networks and the city split

- **Synthetic grids:**
  - sizes 3x3 to 10x10;
  - spacing, lanes and signal control randomised;
  - training only, as a shape-agnostic base.
- **OSM districts:**
  - built with OSMnx (licence to check when added; OSM data is ODbL);
  - districts of roughly 1–4 km² from about 12–15 cities;
  - several districts per city.
- **Split by whole city**, fixed in the E3 write-up before generation:
  - **training cities**: about 8–10;
  - **validation cities**: 2, used for early stopping and conformal
    calibration;
  - **held-out cities**: 3, touched only once, in E3.
- **Proposed held-out cities:**
  - **Hong Kong (Aberdeen, Tuen Mun)**, the Phase 4 real-data case, so that
    E5 later uses a model that never saw Hong Kong;
  - **one Dutch city**, the NDW data anchor;
  - **one city whose street pattern differs from the training mix**, e.g. an
    irregular old-town network if training is grid-heavy.
- **Training and validation cities:**
  - chosen for diversity (grid, radial, irregular; different continents);
  - not chosen for data availability, because demand is synthetic (D4).
- **Size to be checked first:** how large a district UNsim runs in reasonable
  time is not known. The scenario-library row should report run time per
  district before the city list is fixed.

### D4. Demand, incidents and levers (dataset row)

- **Demand:** synthetic, because no OD data is used in Phase 2.
  - Origins and destinations at the district boundary and at zone centroids.
  - Gravity-like OD scaled so that the busiest links reach a target
    volume-to-capacity ratio drawn from a declared range (proposed 0.5–1.3),
    with a peak profile in time.
  - This is generated demand, labelled as such in the flow ledger sense; it
    claims nothing about the real city.
- **Incidents:** lane blockages at random links, with random start times and
  durations.
- **Levers:**
  - random settings within each lever's declared range (meter rates, speed
    limits, lane closures, signal green shares);
  - plus rollouts under the reference controllers (ALINEA, max-pressure,
    Webster, and VSL and perimeter once built), so that the data covers the
    states those controllers produce.
- **Merge priority:** randomised over 0.75–0.95 (rule 8).
- **Seeds and sizes:** declared with the dataset. The numbers follow the run
  time measured in D3. No count is proposed before that.

### D5. E3 metrics, horizon and proposed tolerances

**Horizon.** 30 min primary. 15 and 60 min reported; 60 min is the roadmap's
upper bound.

**Metrics** on held-out cities, against UNsim:

| # | Metric | Proposed tolerance | Where the number comes from |
|---|---|---|---|
| T1 | Network cost J over the horizon, relative error | within ±15% in at least 90% of held-out scenarios | E2's TTS tolerance against SUMO (±15%) |
| T2 | Ranking of candidate lever settings by ΔJ, per scenario | Spearman ρ ≥ 0.8 (median over scenarios) | E2's ranking tolerance |
| T3 | Sign of ΔJ against do-nothing, levers with \|ΔJ\| above the noise threshold | ≥ 0.8 | Ripple map v1 / v1.1 sign tolerance |
| T4 | Link travel time and link count, relative MAE | **no larger than the UNsim–UXsim disagreement** on the same scenarios | Engine-gap rule: a surrogate that differs from UNsim less than UXsim does is as good as switching engines |
| T5 | 90% prediction intervals for J and link counts | coverage between 85% and 95% | Calibration declared, not inferred |
| T6 | Conservation | exact to float precision (K1) | By construction |

- **Exit test 1 is met** when T1–T3 and T6 pass. T4 and T5 are reported
  against their tolerances and decide whether the uncertainty and link-level
  claims are made; they do not decide the exit.
- **Why J and rankings decide the exit:** Phase 3 uses the model to choose
  among candidate settings. Getting their order and sign right is what makes
  it usable.
- **T4's yardstick** (the UNsim–UXsim gap) is measured on the held-out
  scenarios **before any training**, so it cannot be tuned to the result.
- **Reference results, not tolerances:** Saroj et al.'s 13.6% relative MAE on
  withheld locations and Natterer et al.'s R² 0.76 are quoted in the write-up
  for comparison only.

### D6. Timing protocol (exit test 2)

- **Same machine:** this laptop, 24 logical cores and an RTX 5050 Laptop GPU.
  The installed JAX is the CPU build.
  - JAX's GPU builds target Linux. Using the GPU here would mean WSL2 (to be
    checked).
  - **Proposed:** the exit is timed **on CPU** for both sides. The GPU is
    reported separately if set up.
- **Task:** evaluate N candidate settings for one held-out scenario over the
  30 min horizon, with N = 1, 100 and 1,000.
- **UXsim:**
  - its fastest mode on this machine (C++ if it installs, else Python, and
    said which);
  - candidates run in parallel across all cores with one process per run;
  - wall-clock from scenario ready to J returned.
- **Surrogate:** batched (vmapped) rollout of the N candidates, wall-clock
  over the same span.
- **JIT compile time** is excluded from throughput but reported. In Phase 3
  a decision loop compiles once and reuses the compiled step.
- **Exit test 2 is met** when the surrogate's throughput at N = 1,000 is at
  least 100x UXsim's, and single-run latency at N = 1 is reported alongside.
- **Also reported, not part of the exit:** UNsim's own batched time on the
  same task. If UNsim is already near the surrogate's speed, the surrogate's
  value rests on smoothness and uncertainty rather than speed, and the record
  should say so.

## 5. Order of work after approval

1. **UXsim adapter (row 3).**
   - Needed for T4's yardstick and for the timing.
   - Licence: MIT (section 2.4).
2. **Moving jams (row 4)** before any dataset is generated.
   - They change the truth engine, so a dataset made before them would be
     regenerated afterwards.
   - **Alternatively,** the project lead may decide that the Phase 2 dataset
     uses the current link model and moving jams arrive later, with a
     regeneration.
3. **Scenario generators (row 2):**
   - grids and OSM districts;
   - run time per district measured;
   - city list fixed (D3).
4. **E3 write-up finalised:**
   - the split, scenario counts and the tolerances above, fixed in numbers;
   - T4's engine gap measured;
   - all before training.
5. **Dataset (row 8)**, then **model with K1–K5 (row 9)**, then **E3
   (row 10)**, then the **gradient ripple map (row 11)**.
6. **Independent rows, in any order:**
   - VSL feedback and the perimeter / closure-search controllers (rows 5–6).
     They also feed the dataset as data-generating controllers, so landing
     them before step 5 widens the data.
   - Signals in the environments (row 7). Not needed for E3.

## 6. Decisions for the project lead

1. **Truth engine (D2):** UNsim as the training truth, with UXsim as the
   yardstick and speed reference (proposed); or train on both engines with an
   engine indicator. If UNsim only, the dataset row is reworded.
2. **Held-out cities (D3):** Hong Kong (Aberdeen, Tuen Mun), one Dutch city,
   and one pattern-different city (proposed).
3. **Tolerances and exit reading (D5):** T1–T3 and T6 decide exit test 1; T4
   and T5 are reported with their tolerances (proposed).
4. **Timing (D6):** CPU on both sides, UXsim in its fastest mode on all cores,
   throughput at N = 1,000 (proposed).
5. **Library (2.5):** no GNN dependency; own message passing on Flax NNX plus
   Optax (proposed).
6. **Order (section 5):** whether moving jams land before the dataset
   (proposed) or after, with a regeneration.

### Decision (2 Dec 2026)

The project lead approved all six proposals as written:

1. UNsim is the training truth. UXsim is the speed reference and the
   cross-engine yardstick, not a source of training targets. The COMPASS
   dataset row is reworded to match.
2. The held-out cities are Hong Kong (Aberdeen, Tuen Mun), one Dutch city
   and one city whose street pattern differs from the training mix.
3. T1–T3 and T6 decide exit test 1. T4 and T5 are reported against their
   tolerances.
4. The timing protocol is CPU on both sides, UXsim in its fastest mode on all
   cores, and throughput at N = 1,000.
5. No GNN library dependency: own message passing on Flax NNX, plus Optax.
6. Order: UXsim adapter, then moving jams before any dataset is generated,
   then the rest as in section 5.

**Note for the UXsim adapter:** the README's speed figures for C++ against
Python mode (about 30 s against under 1 s) are a single example, not a
measurement of ours. The adapter row measures both modes on our own
scenarios before the timing protocol uses either.

## 7. Sources

- Sanchez-Gonzalez et al. (2020): https://arxiv.org/abs/2002.09405
- Bragone and Barreau (2026): https://arxiv.org/abs/2610.09946
- Hoedt et al. (2021): https://arxiv.org/abs/2101.05186
- Gas-network GNN surrogate (snippet): https://arxiv.org/html/2607.13610
- Natterer et al. (2025): https://arxiv.org/abs/2501.11057
- Natterer et al., cross-city (snippet; 403): https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6265124
- Saroj, Myers and Niu (2026): https://arxiv.org/abs/2609.14678
- Scalese, Narayanan and Antoniou (2026): https://arxiv.org/abs/2607.19270
- Conformal prediction (snippets): https://arxiv.org/abs/2408.13293,
  https://arxiv.org/abs/2509.12043, https://arxiv.org/abs/2603.16857,
  https://arxiv.org/abs/2503.04981
- UXsim: https://arxiv.org/abs/2309.17114, https://github.com/toruseo/UXsim
- jraph: https://github.com/google-deepmind/jraph, https://pypi.org/project/jraph/
- Flax: https://github.com/google/flax
- jax-geometric: https://pypi.org/project/jax-geometric/
