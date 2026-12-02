# Signals and reference baselines: literature and plan

**Date:** 2 Dec 2026. **Phase 1, layer L0.** Checklist rows "Signals
(fixed-time, actuated, max-pressure)" and "Reference controllers". **Purpose:**
meet the remaining Phase 1 exit criterion, "literature baselines reproduced in
direction (e.g. max-pressure ahead of fixed-time under congestion)", by
building signals and the signal reference controllers in the UNsim engine.
This note records the literature (rule 4) and the proposed plan with its
tests, tolerances and directions declared **before any run**.

**Status (2 Dec 2026):** go-ahead given without SUMO; built and run.
Known answers K1-K8 pass. By the proposed exit reading (K1-K8 and D1-D6)
the criterion is **not met**: D3 fails for MP2 only and D6 fails. See
[results](#6-results-2-dec-2026). Closed with a narrower claim
([decision](#decision-2-dec-2026)).

Source labels: **(read)** full text read in this session; **(review)** taken
from the 2026 max-pressure review below, primary paper not read;
**(summary)** read through a model-extracted summary of the paper's HTML, so
numbers must be checked against the paper's own tables before we quote them
as reference values. Varaiya (2013) itself could not be retrieved (publisher
returned 403); its theorem is stated here as Kouvelas et al. and the review
restate it.

## 1. Max-pressure: the model and what it proves

**Origin.** Max-pressure (MP), or back-pressure, comes from multihop radio
scheduling (Tassiulas and Ephremides, 1992) and was adapted to signalised
networks independently by Wongpiromsarn et al. (2012) and Varaiya (2013)
**(review)**.

**Model behind the proof.** A store-and-forward network: each turning
movement (l, m) from incoming link l to outgoing link m has its own **point
queue**, with unlimited storage; arrivals at entry links are i.i.d.; mean turn
ratios r and saturation flows c are known; a movement discharges
min(saturation flow, queue) when green **(review)**.

**Control law.** Movement weight
w(l,m) = x(l,m) − Σ_p r(m,p) x(m,p): upstream queue minus the
turn-ratio-weighted downstream queues (review, eq. 5). Phase pressure is the
sum over its movements of saturation flow × weight; the controller activates
the phase with the largest pressure **(review)**.

**Theorem (as restated).** MP stabilises the queues (bounded time-average
mean queues) for every demand strictly inside the capacity region, so it
maximises the stable throughput. For a demand in the interior of that region
some fixed-time plan also stabilises it, but a fixed-time plan tuned for one
demand need not stabilise another **(read: Kouvelas et al. 2014, restating
Varaiya 2013)**. The proof needs point queues; finite storage and spillback
violate it, and stability is usually checked only in simulation on a few
demand scenarios **(review)**.

**What breaks it in practice** **(review)**:

- **Finite storage / spillback.** The original MP "cannot explicitly prevent
  queue spillback". Fixes: normalise queues by storage (Kouvelas et al.,
  2014, below), capacity-aware back-pressure with a convex pressure function
  and work conservation (Gregoire et al., 2015, *IEEE TCNS* 2(2)), a
  remaining-capacity penalty (Hao et al., 2020), position-weighted
  back-pressure that keeps the stability proof with finite internal storage
  (Li and Jabari, 2019).
- **Lost time from switching.** Early MP ignores it. Cyclic MP with a fixed
  cycle subtracts the lost time from the cycle (Kouvelas et al., 2014;
  Pumir et al., 2015; Mercader et al., 2020); Le et al. (2015) split green by
  a softmax of phase pressures and keep the stability proof; Levin, Hu and
  Odell (2020, *TR-C* 120) use a fixed phase order, a minimum green and an
  adaptive cycle; Hsieh et al. (2017) bias towards the current phase.
- **Parameters matter.** Barman and Levin (2022): acyclic MP generally had
  the lowest delay of their variants, and performance was sensitive to the
  decision interval and maximum cycle, with no single setting best everywhere.
  The review's own SUMO comparison found update frequency "substantially"
  affects all time-step-based variants.
- **Route choice.** Smith and Mounce (2024): with Wardrop re-routing, adding
  downstream pressure raised equilibrium delay at one of two junctions without
  reducing it at the other (one small network; not general).

## 2. Published directions we can reproduce

### 2.1 Kouvelas, Lioris, Fayazi and Varaiya (2014) — the cleanest design **(read)**

*Maximum pressure controller for stabilizing queues in signalized arterial
networks*, TRR 2421
([PDF](https://connected-corridors.berkeley.edu/sites/default/files/Max-Pressure%20Controller%20for%20Stabilizing%20Queues%20in%20Signalized%20Arterial%20Networks.pdf)).

- **Model:** an event-based store-and-forward (point-queue) simulator in
  Python, validated against NGSIM arterial data; Poisson arrivals and
  stochastic turns; optional finite link storage.
- **Network:** a fictitious arterial grid, 4 signalised intersections and 12
  one-way links, 2 stages per intersection (no left turns), four entry-to-exit
  routes. Fixed cycle and offsets; minimum green 5 s; intergreen 5 s; 1 h
  horizon. The cycle reads "62" in the extracted text (the symbol was lost;
  presumably the cycle in seconds).
- **Pressure:** storage-normalised,
  p_l = s_l (x_l / x_l,max − Σ_m r_lm x_m / x_m,max); stage pressure is the
  positive part of the sum over its links. Exit links have zero downstream
  term.
- **Controllers:** MP1 activates the max-pressure stage, called **twice per
  cycle**; MP2 splits the cycle's effective green **in proportion to stage
  pressures, once per cycle**.
- **Design:** two demands, D1 and D2, and two fixed-time plans FT1 and FT2,
  each computed to stabilise its own demand; the demands are built so that **no
  single fixed-time plan stabilises both**. Runs continue for a second hour on
  the other demand.
- **Results (Table 2, total travel time, veh-h, sums over routes):**

  | Run | FT | MP1 | MP2 |
  |---|---|---|---|
  | D1, plans for D1 (FT1) | 18.18 | 14.69 | 19.75 |
  | then D2, same plans | 97.83 (queues grow without bound) | 17.00 | 23.01 |
  | D2, plans for D2 (FT2) | 21.87 | 16.18 | 23.88 (finite storage) |
  | then D1, same plans | 52.90 | 15.65 | 22.44 |

  Directions: a mismatched fixed-time plan is unstable while both MP versions
  stay bounded; MP1 (more frequent decisions) beats MP2 in every case; finite
  vs infinite storage "does not seem to play an important role" in these
  runs. Against the *matched* fixed-time plan, MP1 was lower and MP2 higher.

### 2.2 Tsitsokas, Kouvelas and Geroliminis (2023) — congestion levels **(summary)**

*Two-layer adaptive signal control framework for large-scale
dynamically-congested networks*, TR-C 152, 104128
([arXiv 2210.10453](https://arxiv.org/abs/2210.10453)). Store-and-forward
model with finite storage and spillback (no transfer into a congested link),
1 s step, Barcelona centre (>1,500 links, >900 nodes); cyclic MP updated each
cycle (90–100 s), green proportional to pressure, minimum green 7 s, change
capped at 5 s per cycle; baseline: fixed-time plans.

| Total travel time vs fixed-time | Moderate congestion | High congestion |
|---|---|---|
| MP at all nodes | −10.6% | −0.2% |
| MP at selected critical nodes | −14.5% to −18.8% | −3.4% to −7.6% |
| Perimeter control only | −0.5% | −7.6% |
| Perimeter + MP | about −17% | about −15% to −16% |

Direction: **MP gains over fixed-time at moderate congestion but vanish at
gridlock-level congestion** unless perimeter control holds accumulation
below critical; full-network MP can do worse than partial MP. (Numbers from
the summary; verify against the paper's tables before quoting.)

### 2.3 Other MP evidence **(review)**

- Ahmed et al. (2024a), Aimsun, 33 intersections: network-wide delay-based MP
  −8.2% total travel time vs fixed-time; selected subsets did better.
- Field: Mercader et al. (2020), one intersection in Jerusalem, about 4% lower
  normalised travel time than historical fixed-time; Dixit et al. (2020),
  seven intersections in India and Indonesia, approach delay −12% to −30% vs
  fixed-time (MP-inspired, no downstream term); Zoabi and Haddad (2025),
  Nesher, lower queues than the existing actuated controller.
- No study in the parts of the review we read reports MP worse than
  fixed-time overall; the "not better" cases are side effects (worse delay
  for conflicting movements, sensitivity to parameters, low connected-vehicle
  penetration).

## 3. Fixed-time (Webster) and actuated control

**Uniform delay (deterministic queueing).** For an approach with cycle C,
effective green ratio λ = g/C, arrival flow v and saturation flow s, the
uniform delay per vehicle is UD = (C/2)(1 − λ)² / (1 − v/s), valid for stable
flow (v < λ s) and uniform arrivals; random and platoon effects are not
included ([NPTEL lecture 35, eq. 5](https://archive.nptel.ac.in/content/storage2/courses/105101008/572_Delay_A/point4/point.html))
**(read)**. In a deterministic engine only this term applies, which makes it
a known answer (section 5).

**Webster (1958).** Webster's optimal cycle minimises his full delay formula
(uniform term, a random-arrival term and an empirical correction) for an
isolated *undersaturated* intersection; it is commonly written
C₀ = (1.5 L + 5) / (1 − Y), with L the lost time per cycle and Y the sum of
critical flow ratios, and greens split in proportion to the critical flow
ratios. Sources found note it overestimates the cycle at high degrees of
saturation and fails as Y → 1. **The formula was not checked against
Webster's paper or the HCM in this session**; check before use. In a
deterministic model without the random term, delay grows with C above the
shortest stable cycle L / (1 − Y) (derived from UD), so Webster's C₀ is a
practitioner's choice for the baseline, not the deterministic optimum.

**Actuated control.** Phases are called and extended by detectors: a phase
gaps out when no vehicle arrives within the passage time after minimum green,
and maxes out at its maximum green ([FHWA Signal Timing Manual, 2008,
ch. 5](https://ops.fhwa.dot.gov/publications/fhwahop08024/chapter5.htm))
**(secondary)**. An FHWA-cited review reports Staunton (1976) found
full-actuated control with 2.5 s extensions always better than pre-timed
**(secondary)**. We found **no primary source** stating the size of the
actuated-vs-fixed-time gap by demand level in a macroscopic model. The
directions we would test for actuated control (section 5) are therefore
derived from its mechanism, not borrowed from a published number.

**Macroscopic representation.** In a link transmission model the downstream
end of a link already behaves as a point queue at the stop line: the link can
send min(N_up(t − L/v_f) − N_down(t), capacity). A signal is therefore a
time-varying outflow capacity: saturation flow on green, zero on red and
intergreen. Physical queues and spillback come from the LTM's receiving side,
which the store-and-forward models of section 2 add by hand.

## 4. Where signals go in the UNsim engine

What exists (read in `ripple_lab/engine_unsim.py`):

- Both paths already take **per-step outflow capacities per link**: the Python
  path sets `capacity_out` on UNsim links each step; the JAX path passes
  `cap_out_k` to `JaxModel.step`. A signal schedule maps onto this directly,
  so no change to UNsim's node models is needed.
- UNsim 0.16.0 has **no signals**, but has general nodes solved by the
  incremental node model with a per-inlink **turning-fraction** matrix
  (`addNode(turning_fractions=...)`). The engine currently turns `fixed_splits`
  into **per-node** diverge ratios and refuses nodes with several inlinks and
  outlinks; the JAX drop path's `direct` matrix is per node too. Signalised
  junctions need per-inlink turning fractions in both places.
- The capacity drop (`drop="ltm"`) flags any link that cannot send its
  demand. A red light would trigger it, and saturation flow is already a
  discharge-from-standstill rate, so applying the drop at signal approaches
  would double-count.

## 5. Proposed plan (awaiting go-ahead)

### 5.1 Build

1. **Scenario spec v0.2** (`docs/scenario-spec.md`, `ripple_lab/scenario.py`):
   - lever `signal`: `lever_id`, `node_id`, `stages: [{stage_id, link_ids}]`
     (incoming links with right of way), `intergreen_s`, `min_green_s`,
     `max_green_s`, optional `cycle_s`; saturation flow = the approach link's
     capacity;
   - `fixed_splits` at a junction read per incoming link
     (`from_link_id → to_link_id` shares, already the spec's shape), becoming
     UNsim turning fractions;
   - signal times must be whole multiples of `dt_s` (error otherwise); signal
     scenarios run at `dt_s = 1`.
   - v1 phasing is **approach-based**: every movement from an incoming link
     moves in the same stage. Protected turns need separate bay links, which
     the scenario author adds as ordinary links (no engine change).
2. **Engine** (`ripple_lab/engine_unsim.py`), both paths:
   - general junctions with per-inlink turning fractions (Python: UNsim
     `turning_fractions`; JAX: per-inlink `direct` rows);
   - a signal schedule (active stage per step, or none for intergreen/all-red)
     expanded to per-step `capacity_out` on the stage's links: full capacity
     on green, zero otherwise;
   - controllers return, per signal lever, a stage plan for the next decision
     interval; the engine expands it step by step (keeps the JAX chunk
     structure: one jitted chunk per decision interval, with a per-step
     capacity array instead of a constant);
   - signal approaches exempt from capacity-drop onset;
   - `Observation` adds, per signal approach, the stop-line queue
     N_up(t − L/v_f) − N_down(t), vehicles on the link, and the link's
     storage (lanes × length × jam density).
3. **Controllers** (`ripple_lab/control.py` or a new `signals.py`):
   - **FT**: given cycle and greens; helper for Webster's split and C₀ (after
     the formula is checked);
   - **Actuated**: fixed stage order; after minimum green, gap out when the
     stop-line queue has cleared and the arrival flow is below a gap-equivalent
     threshold; max out at maximum green; skip stages with no queue;
   - **MP1**: Kouvelas MP1, max-pressure stage every decision interval
     (default half a cycle), intergreen on every switch, storage-normalised
     pressure; variant flag for Varaiya's un-normalised weights;
   - **MP2**: Kouvelas MP2, cycle green split in proportion to stage pressure
     once per cycle, minimum greens kept.
   - Per-movement queue = turning fraction × stop-line queue (fixed splits,
     as in the literature). Route choice with MP is left out (section 5.5).
4. **Scenarios** (`scenarios/`): `signal_isolated.json` (one junction, two
   crossing one-way approaches); `signal_grid_2x2.json` (Kouvelas-type, 4
   junctions, 12 one-way links, 2 stages, cycle 62 s, min green 5 s,
   intergreen 5 s, demands D1 and D2 built so no single fixed-time plan
   stabilises both, each FT plan from the same linear-inequality construction);
   `signal_grid_congested.json` (a larger grid with turns and short links,
   moderate and high demand, sized so fixed-time reaches spillback at high
   demand).
5. **Benchmark**: signal levers in `RippleEnv` / `RippleParallelEnv` (one
   agent per junction, discrete stage action) and baseline rows FT, actuated,
   MP1, MP2 in the leaderboard format.

### 5.2 Known-answer tests (engine physics, before any controller comparison)

| # | Test | Pass if |
|---|---|---|
| K1 | Uniform delay: isolated approach, constant v < λ s, long link, whole cycles | mean delay per vehicle within max(2%, 0.5 s) of (C/2)(1 − λ)²/(1 − v/s) |
| K2 | Oversaturated approach | discharge per cycle = s·g within one step's flow; queue grows at v − s g/C within 1% |
| K3 | Red and intergreen | zero outflow on red/intergreen; vehicles conserved to 1e-6 |
| K4 | Spillback | a short downstream link held on red fills to its storage (lanes × L × k_jam within 1 veh), then the upstream junction's flow into it is zero while its own green continues |
| K5 | Python vs JAX path, same schedule, no drop | cumulative counts agree within 1e-6 veh |
| K6 | Turning fractions at a 4-leg junction | outflows split by the given fractions within 1e-6 |
| K7 | Actuated at saturation, max greens = FT greens | identical to FT (exact) |
| K8 | MP work conservation: one approach empty | the empty stage gets no green beyond its minimum |

### 5.3 Directions declared before any run

Stability rule (declared now): over the last 30 min of a demand period, the
least-squares slope of vehicles in the network divided by total entry flow is
**≥ 5% → unstable**, **≤ 1% → stable**; in between is reported as
undecided. Runs: deterministic demand and 10 seeds of the engine's demand
noise (S4), as Kouvelas used Poisson arrivals.

| # | Scenario | Direction (from) | Pass if |
|---|---|---|---|
| D1 | 2x2 grid, matched plans | FT1 stable on D1, FT2 stable on D2 (Kouvelas) | stable by the rule, deterministic and ≥ 9 of 10 seeds |
| D2 | 2x2 grid, mismatched plans | FT1 on D2 and FT2 on D1 unstable (Kouvelas) | unstable by the rule |
| D3 | 2x2 grid, both demand orders | MP1 and MP2 stable throughout (Kouvelas; Varaiya's theorem) | stable by the rule |
| D4 | 2x2 grid, mismatched | MP total time below mismatched FT (Kouvelas) | MP1 and MP2 lower in every seed |
| D5 | 2x2 grid, all runs | MP1 ≤ MP2 total time (Kouvelas, 4 of 4) | in ≥ 8 of 10 seeds per run |
| D6 | congested grid, moderate demand | MP ahead of FT under congestion (Tsitsokas; review) | MP1 total time below Webster FT, deterministic and ≥ 8 of 10 seeds |
| D7 | congested grid, high demand | MP's gain shrinks at gridlock-level demand (Tsitsokas) | relative gain at high < relative gain at moderate; gridlocked junctions reported |
| D8 | isolated junction, v/c ≤ 0.5 | actuated below FT delay (mechanism: shorter effective cycle; Staunton 1976, secondary) | actuated mean delay < FT with C = actuated maximum cycle |
| D9 | isolated junction, v/c ≥ 0.95 | actuated converges to FT (mechanism: greens max out) | within 5% of FT delay |

Reported, no direction declared: MP vs *matched* FT on the 2x2 grid
(Kouvelas: MP1 lower, MP2 higher, in a stochastic model; without noise a
tuned plan may win), finite vs effectively unlimited storage, actuated vs MP.

**Rule 8.** On the 2x2 grid only one approach is green into any link, so the
merge priority never acts and does not apply. On the congested grid, where two
approaches in one stage can feed one link (through plus turn), every MP-vs-FT
gain is reported at merge priority 0.75, 0.85 and 0.95.

### 5.4 What meets the exit criterion

Proposed reading: the criterion is met when K1–K8 pass and D1–D6 hold
(D6 being the roadmap's own example). D7–D9 are reported either way; a miss
there is written up, not hidden. ALINEA's direction is already on record
(E1/E2b, with its rule-8 sensitivity) and would be cited, not rerun.

### 5.5 Left out

- Offsets and green-wave coordination; pedestrian phases; signal-timing
  optimisation through gradients (Phase 3 supervisor work).
- MP with dynamic route choice (open question in the literature; Smith and
  Mounce, 2024).
- Capacity-aware and position-weighted MP variants (Gregoire et al., 2015; Li
  and Jabari, 2019), beyond the storage-normalised Kouvelas form.
- Perimeter control, feedback speed limits and closure search: still on the
  reference-controller row, but not needed for this criterion. Perimeter
  control is what would reproduce Tsitsokas's combined result.
- Moving jams (separate checklist row).

### 5.6 Open questions for the project lead

1. **SUMO in the comparison?** Recommendation: not for the exit criterion.
   The directions come from the literature and the physics from known
   answers. SUMO has native fixed-time and actuated programmes and MP via
   TraCI, so a one-scenario cross-check (the 2x2 grid) could be added later
   as an E2-style item.
2. **Scope of "reference controllers" for the exit:** signals plus the
   existing ALINEA, with perimeter, speed-limit feedback and closure search
   left on the checklist for later?
3. **Cost:** small. The 2x2 grid at 1 s steps over 2 h is 7,200 steps per
   run; about 4 controllers × 2 orders × 11 demand draws, plus the congested
   grid at 3 merge priorities. No long all-core runs are expected; any that
   are will be flagged first.

## 6. Results (2 Dec 2026)

Built as planned (section 5.1 items 1-4) on the UNsim engine:
[`ripple_lab/signals.py`](../ripple_lab/signals.py) (state machine,
controllers, Webster helpers),
[`ripple_lab/signal_scenarios.py`](../ripple_lab/signal_scenarios.py) and
`scenarios/signal_*.json`, the engine changes in
[`engine_unsim.py`](../ripple_lab/engine_unsim.py), and the tests in
[`tests/test_signals.py`](../tests/test_signals.py). Runs:
[`experiments/signals_baselines.py`](../experiments/signals_baselines.py) →
[`results/signals/`](../results/signals/) (Python path, 1 s step,
deterministic demand plus 10 seeds of the S4 noise; 13 minutes on one core).
Item 5 (signal levers in `RippleEnv` / `RippleParallelEnv` and leaderboard
rows) is **not done**.

### 6.1 Known answers: all pass

| # | Result |
|---|---|
| K1 | Uniform delay 11.25 s and 16.00 s per vehicle on the two approaches, equal to the formula to rounding, on both engine paths |
| K2 | Discharge per cycle s·g within one step's flow; queue growth v − s g/C within 1% |
| K3 | No outflow on red or in the intergreen; vehicles conserved to 1e-6 |
| K4 | A 0.1 km link held on red fills to 15 veh, and the upstream green passes nothing more into it (both paths) |
| K5 | Python and JAX paths: counts within 1e-6 veh, identical signal states |
| K6 | Turning fractions 0.2 / 0.5 / 0.3 reproduced within 1e-6 |
| K7 | Oversaturated, actuated runs its maximum greens and discharges as fixed-time |
| K8 | Max-pressure gives an empty approach no green (MP1) or only its minimum (MP2) while vehicles arrive elsewhere |

K8's first run caught a flaw in MP2: when no stage had pressure, it split the
cycle equally and gave an empty approach 26 s. MP2 now keeps the previous
cycle's split in that case. Also checked: the merge priority has no effect at
a signalised junction (it weights road links against on-ramps, and the signal
scenarios have no ramps), so rule 8 does not apply to these runs.

On the isolated junction (part B), fixed-time delay stays within 0.5% of the
uniform-delay formula from v/c 0.1 to 0.95 (the measuring window is not a
whole number of cycles).

### 6.2 Kouvelas-type 2x2 grid (D1-D5)

![2x2 grid](../results/signals/fig_signals_grid_2x2.png)

Total time spent over the run (veh-h, deterministic; 2 h of demand plus the
flush):

| Order | FT1 | FT2 | MP1 | MP2 | Actuated (reported) |
|---|---:|---:|---:|---:|---:|
| D1 then D2 | 809.5 | 1,419.8 | 154.7 | 280.0 | 125.5 |
| D2 then D1 | 1,404.5 | 810.8 | 153.9 | 273.0 | 124.2 |

| # | Verdict | Detail |
|---|---|---|
| D1 | **pass** | matched plans stable, deterministic and 10 of 10 seeds |
| D2 | **pass** | mismatched plans unstable in all four cases, deterministic and 10 of 10 |
| D3 | **fail** (MP2 only) | MP1 stable in all four hours, deterministic and 10 of 10. MP2 "undecided" in one hour per order (growth 1.7% deterministic; 6-7 of 10 seeds stable per hour). Its largest growth in any run was 4.6%, so it never reached the "unstable" threshold either: it oscillates (as Kouvelas et al. note for MP2) rather than diverges |
| D4 | **pass** | MP1 and MP2 below both fixed-time runs in every seed |
| D5 | **pass** | MP1 ≤ MP2 in 10 of 10 seeds, both orders |

Reported (no direction declared): in the first hour, with the plan matched to
the demand, fixed-time is slightly ahead of MP1 (seed means 70.8 vs 74.0
veh-h, and 70.9 vs 73.1). Kouvelas et al. found MP1 lower in their stochastic
model. Actuated control (maximum green 35 s) was lowest everywhere on this
grid.

### 6.3 Isolated junction: actuated vs fixed-time (D8, D9)

![isolated](../results/signals/fig_signals_isolated.png)

Fixed-time 30/30 s (cycle 70 s); actuated with the same maximum greens and a
3 s passage time.

| # | Verdict | Detail |
|---|---|---|
| D8 | **pass** | v/c 0.1-0.5: actuated 6.5-9.2 s against fixed-time 12.0-14.5 s |
| D9 | **fail** | v/c 0.95: actuated 17.5 s vs 19.2 s (−9%); v/c 1.0: 21.7 vs 20.0 (+9%). The two converge only above saturation (1.05: 103.6 vs 105.7; 1.1: 164.3 vs 165.3, within 2%) |

### 6.4 Congested 3x3 city grid (D6, D7)

![city grid](../results/signals/fig_signals_city_grid.png)

Peak entry demand 777 veh/h (1,165 on the arterial) at "moderate" (Webster
degree of saturation 0.85 on the mean flows), and 1.3 times that at "high".
Fixed-time: Webster split of the 80-minute mean flows, cycle 90 s. MP1 decides
every 45 s (half the cycle, as Kouvelas's MP1); MP2 splits each 90 s cycle.

| Total time spent (veh-h) | FT | MP1 | MP2 | Actuated |
|---|---:|---:|---:|---:|
| Moderate, deterministic | 565.4 | 676.0 | 1,295.5 | 318.4 |
| Moderate, seed mean | 634.1 | 712.0 | 1,199.8 | 421.3 |
| High, deterministic | 2,240.2 | 1,950.2 | 2,672.0 | 1,665.6 |
| High, seed mean | 2,355.3 | 2,029.7 | 2,996.1 | 3,545.6 |

| # | Verdict | Detail |
|---|---|---|
| D6 | **fail** | at moderate demand MP1 is *behind* fixed-time: −19.6% deterministic, −4.0% to −22.1% over the seeds (0 of 10 ahead) |
| D7 | **fail** (reversed) | MP1's gain is larger at high demand: +12.9% deterministic, +8.7% to +15.8% over the seeds |

Caveats on this test:

- **"High" here is not gridlock.** No internal link reached 95% of its
  storage under fixed-time or MP1 at either level (MP2 did: 1,858 and 1,388
  link-steps; actuated at high: 68). Tsitsokas et al.'s high scenario has
  gridlocked junctions under fixed-time, so D7 compared different regimes.
- **Actuated** is best deterministically at both levels but fragile under
  noise at high demand: two seeds near 7,950 veh-h, with internal spillback
  and vehicles left at the horizon.
- **MP2** (cycle-based, proportional split, closest in form to Tsitsokas's
  controller) is worst at both levels and the only controller that filled
  internal links at moderate demand.

**Post-hoc sensitivity** (deterministic, run after the declared runs; does
not change the verdicts):

| Variant | Moderate | High |
|---|---:|---:|
| Fixed-time, Webster split, cycle 90 s (declared) | 565.4 | 2,240.2 |
| Fixed-time, cycle 60 s | 3,315.1 | 8,174.3 |
| Fixed-time, cycle 120 s | 514.2 | 1,872.9 |
| MP1 every 45 s (declared) | 676.0 | 1,950.2 |
| MP1 every 20 s | 404.9 | 1,843.6 |
| MP1 every 10 s | 545.7 | 2,329.2 |
| MP1 every 45 s, queues not normalised by storage | 560.8 | 1,683.8 |
| MP1 every 45 s, origin queues counted on entry links | 4,251.7 | 15,042.8 |

On this grid the MP-vs-fixed-time comparison depends strongly on settings that
neither the literature nor our plan fixes: the decision interval (MP1 at 20 s
is ahead of every fixed-time plan tried, at both levels), the storage
normalisation, and the fixed-time cycle. This matches the review's finding
that update frequency "substantially" affects time-step MP variants, and
Barman and Levin's that no single interval and maximum cycle is best
everywhere. In a diagnostic run (not saved), MP1 at 45 s alternated stages at
nearly every decision. That gave the arterial about the same green as the
cross streets, where the Webster plan favours it.

Counting the vertical queue at the origin as part of an entry link's queue
(the unbounded entry queue of Varaiya's model, which our observation leaves
out because a link's queue cannot exceed its storage) made MP1 far worse: the
entry approaches' pressure grows without bound, while internal approaches are
capped at their storage and starve.

### 6.5 Against the exit criterion

| Proposed reading (5.4) | Result |
|---|---|
| K1-K8 | pass |
| D1, D2, D4, D5 (Kouvelas design) | pass |
| D3 (MP stable) | MP1 pass; MP2 fail (oscillates, does not diverge) |
| D6 (MP ahead of FT at moderate congestion) | fail; MP ahead at high demand instead |
| D7-D9 (reported either way) | D8 pass; D7, D9 fail |

What holds:

- the engine's signal physics;
- the published Kouvelas design, in direction: a fixed-time plan carries only
  the demand it was built for, MP1 carries both, MP stays below mismatched
  fixed-time, and more frequent MP decisions are better;
- actuated ahead of fixed-time at low demand.

What does not:

- "MP ahead of fixed-time under (moderate) congestion" on our city grid, with
  the declared settings;
- MP2's stability by the declared rule;
- actuated converging to fixed-time at v/c 0.95-1.0.

Options for the project lead:

- **(a) Narrower claim:** the Kouvelas design is reproduced in direction
  (D1, D2, D4, D5; D3 for MP1), with the city-grid result and its settings
  sensitivity reported as found.
- **(b) A fresh declared city-grid test**, with the MP decision interval and
  the fixed-time cycle fixed from the literature before running, on new
  demand draws, so it is not fitted to this run.
- **(c) Re-scope the criterion's example.**

Not done in this step: signal levers in the benchmark environments and
leaderboard rows (5.1 item 5); a gridlock-level scenario; SUMO (out by
decision).

## Decision (2 Dec 2026)

The project lead chose option (a). The Phase 1 exit criterion "literature
baselines reproduced in direction (e.g. max-pressure ahead of fixed-time
under congestion)" is closed with a narrower claim:

> With signals in the UNsim engine (known answers K1-K8 pass on both paths),
> the Kouvelas et al. (2014) design is reproduced in direction: each
> fixed-time plan carries only the demand it was built for, max-pressure MP1
> carries both and stays far below the mismatched plan (154 against
> 810-1,420 veh-h), and MP1 is below MP2 (D1, D2, D4, D5, D3 for MP1; 10 of
> 10 seeds). Actuated control is ahead of fixed-time at low demand (D8).

Reported as found, not claimed:

- MP2 oscillates and misses the declared stability rule (D3), though it does
  not diverge;
- on the 3x3 city grid, MP1 every 45 s is behind Webster fixed-time at
  moderate demand (−20%, D6) and ahead at high demand (+13%, D7 reversed);
  the comparison depends strongly on the MP decision interval and the
  fixed-time cycle (post hoc, section 6.4), and the grid's high level never
  reached gridlock;
- actuated control does not converge to fixed-time at v/c 0.95-1.0 (D9).

Why this reading: the criterion asks whether the engine reproduces published
directions. The Kouvelas design is a published experiment copied faithfully;
the city grid is our own network and demand, not a replication of Tsitsokas
et al. (2023), and its verdict turns on controller settings rather than on
the engine's physics. The same approach closed the ripple-map criterion
([decision](ripple-map-v1-1.md#decision-2-dec-2026)).

Carried forward, not Phase 1: a declared max-pressure tuning study (decision
interval, fixed-time cycle, a gridlock-level scenario); signal levers in the
benchmark environments and leaderboard rows (5.1 item 5).
