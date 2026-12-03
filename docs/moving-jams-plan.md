# Moving jams: plan, literature and declared tests

Phase 2, layer L0; checklist row "Moving jams (inverted-lambda link model)".
Drafted 2 Dec 2026, **before any code**. **Approved as drafted by the project
lead on 2 Dec 2026** (all four decisions in section 5, as proposed).
**Implemented 2 Dec 2026**: M1–M11 pass; implementation notes in
[section 7](#7-implementation-2-dec-2026), results in
[section 8](#8-results-2-dec-2026).
The approved order puts this row before any dataset is generated, because it
changes the training truth ([plan](phase2-plan-world-model.md), section 5).

## 1. What is missing today

S2 ([write-up](ltm-capacity-drop-s2.md)) took the **node** half of van der
Gun, Pel and van Arem (2017):
- a link that cannot send its demand drops to its accelerating discharge rate
  from that step on;
- an overloaded outgoing link accepts at most its merging discharge rate.

It kept UNsim's **triangular link model**. So:
- queue heads stay at bottlenecks;
- a queue that detaches from a bottleneck cannot grow, because its inflow can
  never exceed its outflow;
- stop-and-go waves cannot form or propagate.

The flag `dropped` already persists across steps, per link. It holds the
discharge rate from the breakdown until a simple release: the link's
free-flow demand no longer exceeds the discharge rate. The link half of the
paper is what this row adds.

## 2. Literature

- **van der Gun, Pel and van Arem (2017, TR-B 98)** is the model to follow.
  Accepted manuscript, read in full (TU Delft repository).
  - **Diagram (section 4.1, their Fig. 6):** an inverted lambda. The free
    branch runs up to capacity (k_C, q_C). The congested branch runs from the
    queue discharge state (k_D, q_D) to jam density, and (k_D, q_D) also lies
    on the free branch. So traffic leaving a queue is in free flow at the
    lower rate q_D. That is what lets a queue's head move upstream.
  - **The coasting state (k_S, q_S), section 4.2.** It is a fixed point on the
    congested branch with k_C < k_S < k_J. Without it, the onset of a jam can
    create backward shocks of infinite speed (their discussion of Lu et al.
    2009, Schreiter et al. 2010). It is the state inside a newly created
    stop-and-go wave. A larger k_S gives shorter, denser waves. The congested
    branch must be linear between k_D and k_S.
  - **Link algorithms (section 5):**
    - Sending flow (Algorithm 4): after the breakdown time τ, outflow is
      capped at q_D.
    - Receiving flow (Algorithm 5): after the separating-shock time T at the
      link exit, the inflow is limited by the coasting state emanating from
      that shock, plus the usual congested-branch constraint.
    - Algorithm 6 marks congestion as dissolved, by checking forward paths at
      rate q_D, and then resets τ and T.
    - The cost per link per step is the same order as the triangular model.
      With a triangular free branch and a linear congested branch, the
      searches over characteristics reduce to single look-backs, as in
      UNsim today.
  - **Node model (section 6, Algorithm 7):** Tampère et al. (2011) extended
    with the two discharge rates, and no memory at nodes. This is what S2
    already runs. They require q_D ≤ q_E ≤ q_C for each link (accelerating ≤
    merging ≤ capacity).
  - **Examples (section 7):**
    - A highway with two on-ramps, where a low on-ramp flow starts a
      stop-and-go wave. A standing queue's head detaches and moves upstream
      once a ramp queue clears.
    - The A13 corridor, with 15% accelerating and 10% merging drops: moving
      and standing queues, oscillations from interacting bottlenecks, and
      waves triggering standing queues at upstream bottlenecks.
    - Shocks stay crisp (the LTM's small numerical error is kept).
  - **No formal convergence test is reported;** the claims are theorems
    (consistency with the triangular case when (k_D, q_D) = (k_C, q_C)) and
    qualitative examples.
- **Han, Yuan, Hegyi and Hoogendoorn (2016, TRR 2560)** extend a
  cell-transmission model, not the LTM: a discharging cell's supply drops
  with the density difference to its upstream cell (fitted on M42 data). It
  is a different, cell-based mechanism and is not adopted. Its empirical
  targets are useful:
  - jam heads travel upstream at 15–20 km/h;
  - outflow from a jam wave is about 30% below free-flow capacity (A13,
    4 Sep 2012: about 6,000 against 8,000 veh/h).
- **First-order models need a trigger.** Han et al. and van der Gun both
  model the propagation of jams, not their spontaneous formation (which is
  stochastic; Laval and Leclercq explain it microscopically). Jams here start
  at merges, lane drops, closures and signals, or from a perturbation of
  demand.
- **Why it matters for the project:**
  - SPECIALIST-type speed control (Hegyi et al. 2008; A12 field test,
    Hegyi and Hoogendoorn 2010) acts on moving jams.
  - A moving queue that meters a downstream bottleneck can change which
    metering plans are good.
  - The world model trained in Phase 2 should see these dynamics if the
    truth has them.

## 3. Proposed model

- **Diagram per piece:**
  - triangular free branch, as now (u, q_C, k_C = q_C/u);
  - queue discharge state q_D = (1 − d_acc) q_C, at k_D = q_D/u;
  - one linear congested branch from (k_D, q_D) to (k_J, 0), with backward
    wave speed w_D = q_D / (k_J − k_D). This is slightly slower than today's
    w = q_C / (k_J − k_C);
  - coasting state (k_S, q_S) on that branch.
  - Under a speed limit, the free branch takes the limit's slope as now, and
    q_D is the drop applied to c(v), as in S2 today.
- **Link model:**
  - Algorithms 4–6, specialised to that diagram, in the JAX step (fixed
    splits and DUO paths);
  - persistent per-link state: τ (the existing `dropped`, extended to a
    time), T and the dissolution bookkeeping of Algorithm 6, all in the
    carry;
  - the step stays one jitted function.
- **Node model:** S2's, unchanged, with q_E from d_merge.
- **A new mode, not a replacement:** `drop="moving"` next to S2's
  `drop="ltm"`. Every recorded S2–S5 and E-series result stays reproducible.
  The Phase 2 dataset would use `drop="moving"`.
- **Not in scope:**
  - spontaneous jam formation;
  - drops on signal approaches (excluded today, as in S2);
  - SPECIALIST itself (reference-controllers row);
  - matching SUMO or UXsim. Neither has this drop, so E2 and the UXsim
    yardstick are unchanged and do not test it.

## 4. Known answers (declared before any code)

Pieces of 0.5 km and steps of 10 s unless stated. Single-class chains with
E1's freeway class: 100 km/h, 2,000 veh/h/lane, 150 veh/km/lane, d = 10%.
So q_D = 1,800, k_D = 18, w_D = 13.64 km/h.

| # | Test | Pass if |
|---|---|---|
| M1 | Zero drop: `drop="moving"` with d = 0 reproduces UNsim's triangular step | cumulative curves to 1e-9, E1 normal and incident, fixed splits and DUO |
| M2 | Standing queue at a 3 → 2 lane drop (E1-like chain): discharge | (1 − d) × 2 × 2,000 = 3,600 veh/h within ±1%; the same as `drop="ltm"` within ±1% |
| M3 | Moving jam: a 3-lane chain, full closure of the last piece for 5 min, then reopened, with constant inflow q_D per lane. Head speed | −w_D = −13.64 km/h within ±5%, from the times the jam head leaves successive pieces |
| M4 | The same jam: outflow from its head | q_D per lane within ±1% |
| M5 | The same jam, inflow exactly q_D: the jam neither grows nor shrinks | vehicles in the jam constant within ±2% over 20 min |
| M6 | Inflow below q_D (1,200 veh/h/lane): the jam dissolves from its tail | dissolution time within ±10% of shock theory (tail shock between the inflow state and the jam state) |
| M7 | Inflow at capacity (2,000 veh/h/lane): the jam grows by emanating the coasting state | tail speed within ±10% of the shock speed between the inflow state and (k_S, q_S) |
| M8 | Conservation | every node and step to 1e-9; no negative occupancy or flow |
| M9 | Discretisation | jam head speed and TTS of M3 change by less than 2% between (dt 10 s, piece 0.5 km), (5 s, 0.5 km) and (5 s, 0.25 km) |
| M10 | Detachment: on a merge, a standing queue forms while the ramp is busy; when ramp demand stops, the queue's head moves upstream (van der Gun section 7.1) | the head leaves the merge piece within one step of the ramp demand ending, then moves at −w_D within ±5% |
| M11 | JAX gradients through a run with a moving jam | finite, and within 5% of central finite differences on 3 meter settings (smooth regions) |

**Expected directions** (reported, not pass conditions):
- E1 normal and incident: TTS with `drop="moving"` at least that of
  `drop="ltm"`. Queue heads may now leave the lane drop, but the discharge
  rate is the same.
- Stop-and-go waves appear on E1 only if something triggers them. The
  lane-drop queue may stay standing. Which happens will be reported, not
  forced.
- The head speed of 13.6 km/h is below the 15–20 km/h of Han et al. It
  follows from E1's diagram, and is not tuned.

## 5. Decisions for the project lead

1. **Follow van der Gun et al. (2017)** in full (link Algorithms 4–6 on top
   of S2's node model), as a new `drop="moving"` mode. *Alternative:* replace
   `drop="ltm"`. That is simpler, but old results would no longer reproduce
   from current code without pinning.
2. **Coasting state.** Proposed: k_S = 40 veh/km/lane on E1's class, so
   q_S = 1,500 veh/h/lane and the fastest backward shock is −25 km/h. In the
   spec as `physics.coasting_density` (veh/km/lane, a fraction of jam density
   for other classes: 40/150 = 0.27 of k_J). A ±50% sensitivity is reported
   once.
3. **Two drops.** Keep one `capacity_drop` for both, as now (d_acc = d_merge
   = 10%). Or add `capacity_drop_merging`, as the A13 example used (15% and
   10%). Proposed: one value now, and the field later if an experiment needs
   it (as S2 recorded).
4. **Dataset.** The Phase 2 dataset uses `drop="moving"`, with lane closures,
   incidents and ramp surges as the triggers. No synthetic perturbations
   unless an experiment needs them.

**Decision (2 Dec 2026):** approved as drafted:
1. a new `drop="moving"` mode beside `drop="ltm"`;
2. coasting density 40 veh/km/lane on E1's class (0.27 of jam density),
   with a ±50% sensitivity;
3. one `capacity_drop` for both discharge rates;
4. the Phase 2 dataset uses `drop="moving"`, triggered by closures,
   incidents and ramp surges.

## 6. Order of work after approval

1. Diagnostic: what `drop="ltm"` does today on the M3 setup (to show the
   difference; reported, not tested).
2. Link model in the JAX step (fixed splits), then M1, M2, M8.
3. M3–M7, M9, M10.
4. DUO path, M1 on route-choice scenarios, M11.
5. Spec field, write-up with results, and COMPASS, tracker and update log.

## 7. Implementation (2 Dec 2026)

Code: `JaxModel._dissolve`, `_moving_links` and `_moving_update` in
[`engine_unsim.py`](../ripple_lab/engine_unsim.py), on both the fixed-split
step and the route-choice (DUO) step. Builders and measurements:
[`jam_scenarios.py`](../ripple_lab/jam_scenarios.py). Tests:
[`test_moving_jams.py`](../tests/test_moving_jams.py). Script:
[`experiments/moving_jams.py`](../experiments/moving_jams.py).

- **Which links.** Road pieces that can drop (they have a next link and are
  not signal approaches) take the inverted-lambda model. Ramp stubs and
  signal approaches keep `drop="ltm"`'s triangular links and drop rule.
- **Single look-backs.** Every free-flow state travels at u and every
  congested state at −w_D, so Algorithm 4 is UNsim's sending flow plus the
  discharge cap N(x_L, σ) + q_D (t − σ) while t ≤ τ. Algorithm 5 is the
  inflow capacity, the congested look-back along −w_D once T can have
  reached the entry, and the coasting constraint N(x_L, t₁) + q_S (t − t₁) +
  k_S L once the fastest backward shock (their eq. 25: 25 km/h on E1's
  class) can have.
- **State per link,** carried through the scan: T, the forward-path time t₀
  of Algorithm 6, σ with N(x_L, σ), and τ. A held link sets T to now (if
  unset), σ to the end of the step and τ to infinity. A road piece whose
  exit is limited by its own capacity (a closure on it) also sets T, so its
  queue is seen upstream, but not σ and τ, as in S2.
- **Dissolution (Algorithm 6)** tries one forward path per round and sweeps
  all exit times in the window at once. Rounds per step: the free-flow
  crossing time in steps plus two; any rest carries to the next step.
  Congestion older than the window is kept as one number, the minimum of
  N(x_L, s) − q_D s over it. That is exact: the sweep stops at the first
  exit time below the threshold, which lies at or before that minimum.
  Dissolution uses each piece's normal q_D (closures and limits change the
  discharge cap, not this test).
- **Window.** UNsim's carry window is lengthened to cover the slower
  congested look-back (L / w_D).
- **Spec.** `physics.coasting_density` is the coasting density as a share
  of jam density, default 40/150, so 40 veh/km/lane on E1's class
  ([spec](scenario-spec.md)). The plan named the field; it holds a share,
  not veh/km/lane, so one value fits every class. *Changed 3 Dec 2026: a
  share of jam density did not fit urban classes. The field is now a share
  of the way from critical to jam density, default 20/130, which keeps
  E1's 40 veh/km/lane
  ([decision 1](scenario-generators-plan.md#5-decisions-for-the-project-lead)).*

## 8. Results (2 Dec 2026)

Output: [`results/moving_jams/`](../results/moving_jams/) (diagnostic,
measured known answers, corridors, sensitivity, and a time-space figure).

**Diagnostic (step 1).** On the M3 chain, `drop="ltm"` keeps the queue head
at the former closure (km 9.5) for the rest of the hour. It discharges
5,400 veh/h, equal to the inflow, so its 450 extra vehicles never leave.
The jam-density block does move upstream, but behind it the queue spreads
at the triangular congested density (33 veh/km/lane) over the whole chain.
Without any drop, the head moves upstream at about 15 km/h while
discharging 6,000 veh/h, and the jam is gone by minute 53. Under
`drop="moving"` the jam travels intact at 13.6 km/h with free flow at q_D
downstream ([figure](../results/moving_jams/fig_closure_chain.png)).

**Known answers.** All pass (`tests/test_moving_jams.py`, 20 tests):

| # | Measured | Declared |
|---|---|---|
| M1 | E1 normal and incident, two routes, dynamic Braess: equal to UNsim to 2×10⁻¹⁰ veh with the new code active | 1e-9 |
| M2 | 3,600.0 veh/h, the same as `drop="ltm"` (TTS equal) | 3,600 ±1% |
| M3 | −13.6364 km/h | −13.64 ±5% |
| M4 | 5,400.0 veh/h | q_D per lane ±1% |
| M5 | 0.6% largest change over minutes 20–40 | ±2% |
| M6 | lifetime 8.83 min after the reopening (theory 8.80) | ±10% |
| M7 | −25.7 km/h (theory −25.0) | ±10% |
| M8 | every node and step to 1e-9; nothing negative (two jams, lane drop, E1 incident) | 1e-9 |
| M9 | head speed equal to 0.001%, TTS within 0.08% across the three grids | <2% |
| M10 | merge outflow 4,400 → 5,400 veh/h the step after the last ramp vehicle; head at −13.6364 km/h | one step; ±5% |
| M11 | gradients finite; directional derivatives within 10⁻⁴ of central differences at fractions 0.9, 0.7, 0.5 | 5% |

Readings of the declared tests:
- M1's "to 1e-9" was read relative to the largest cumulative count, as in
  S2 and R2.
- M6's time was measured from the reopening, the stricter reading.
- M10's "leaves the merge piece within one step" was read as the merge
  piece discharging at q_D within one step. At 13.6 km/h the head needs 13
  steps to cross a 0.5 km piece. The piece's density ten minutes later
  shows the difference: 18 under `moving`, 33 (still queued) under `ltm`.
- One check was added that was not declared: the jitted loss equals the
  stepped run's TTS plus its charge for vehicles left at the horizon.

**E1 and route choice** (expected direction: `moving` ≥ `ltm`):

| Scenario | TTS `ltm` (veh-h) | TTS `moving` (veh-h) |
|---|---:|---:|
| E1 normal | 6,458 | 6,580 (+1.9%) |
| E1 incident | 8,845 | 9,055 (+2.4%) |
| Two routes (10% drop) | 751.0 | 751.0 |
| Dynamic Braess, bridge (10% drop) | 1,275.7 | 1,275.7 |

On the two route-choice networks the queues stand at their bottlenecks, so
the counts, and with them the route costs, are the same.

**Coasting density sensitivity** (decision 2):
- −50% (20 veh/km/lane) equals the critical density, where the coasting
  state no longer bounds the backward shock speed. The model refuses it,
  so −25% (30) is reported instead.
- E1's TTS is the same at 30, 40 and 60. Its mainline inflow never exceeds
  q_D, so no coasting state is emitted (their Corollary 1).
- The growing jam of M7 shows a discretisation effect:

| k_S (veh/km/lane) | Tail speed (km/h) | Shock theory | Error |
|---|---:|---:|---:|
| 30 | −45.0 | −36.4 | +24% |
| 40 | −25.7 | −25.0 | +3% |
| 60 | −20.0 | −19.3 | +4% |

**Finding: a growing jam's tail runs ahead by up to one step per piece.**
The measured speeds are exactly L / (Δt (⌈L / (|w| Δt)⌉ − 1)):
- The coasting constraint starts in the step in which the fastest backward
  shock reaches the entry.
- The upstream link is then held in that step, and its T is the step's
  start, as in their Algorithm 7.

So each piece gains up to one step. The error is small when the shock needs
many steps per piece: 7.2 steps on E1's class at 10 s, hence M7's 3%. It is
large when it needs few. Head speeds (M3, M10) are exact, because
dissolution works with fractional times. A fractional T (the shock's
arrival time) would remove the effect but departs from the paper, so it is
left as a decision for the project lead. *Resolved in section 9; the
table above is from before the fix.*

## 9. Fractional T (decided 2 Dec 2026)

The project lead chose to fix the tail error with a fractional T.

**Change, as declared.** A link held by its downstream link no longer
takes T = the step's start (their Algorithm 7). Its T is the time within
the step at which the downstream link's receiving constraint started to
bind.
- For each receiving constraint of a moving link that is active by the
  step's end:
  - Take the line through the constraint's cumulative value at the
    step's start and end.
  - Find where it meets the demand directed at the link (N(x₀, k) plus
    that demand over the step).
  - The meeting time is no earlier than the constraint's activation
    time: T + L/(|w|Δt) for the coasting constraint, T + L/(w_D Δt) for
    the congested look-back.
  - The inflow capacity binds from the step's start.
- The earliest of these is the downstream link's onset. A held link takes
  the earliest onset among its overloaded downstream links.
- If none is overloaded (the link is held by a merge's priorities), the
  step's start is kept.
- A link limited by its own exit capacity keeps T = the step's start
  (closures begin on step boundaries).

This departs from the paper's integer T.

**Before the change** (measured on the M7 chain, tail between km 1 and 8;
theory is the shock between the inflow state and the coasting state):

| Inflow (veh/h/lane) | k_S 30 | k_S 40 | k_S 60 |
|---|---:|---:|---:|
| 2,000 (shock at the fastest backward speed) | +23.8% | +2.9% | +3.5% |
| 1,900 (slower shock) | +7.3% | +5.0% | +9.7% |

**Declared tests, before running:**

| # | Setup | Pass |
|---|---|---|
| F1 | The six cases above | tail speed within ±3% of shock theory |
| F2 | M1–M11 | pass at their declared tolerances, unchanged |
| F3 | The full test suite | passes |

The results files, E1 and the route-choice TTS, and the coasting-density
sensitivity are rerun and reported. They are not tested.

**How it went.** Three runs before the declared tests passed. Each
change is recorded here; no test or tolerance was changed.

1. **T alone.** F1 passed at capacity for k_S 40 and 60 (+0.1%, −0.0%).
   It failed for the other four cases: +23.8% at capacity with k_S 30,
   and +7.2%, +5.0% and +9.7% at 1,900.
   - The cause is in `drop="ltm"`'s node rules, which the moving model
     keeps. When a receiving constraint starts to bind late in a step,
     the receiving link is overloaded, so its inflow is capped at q_m for
     the whole step.
   - The held link's outflow is likewise capped at q_a for the whole
     step. Holding starts at the step's start after all.
2. **The node caps from the onset.**
   - A held link sends D until its exit-side onset θ and q_a after it:
     a cap of θ D + (1 − θ) q_a.
   - An overloaded link takes in the demand directed at it until its own
     onset and q_m after it.

   F1 then passed: at capacity within ±0.1%, at 1,900 between +1.2%
   and +2.4%. But the full suite failed M1 on E1's incident variant.
   With zero drop, `moving` differed from UNsim by 1.6 vehicles
   (1×10⁻⁴ of the largest count; TTS equal to 10⁻¹⁰).
   - UNsim always applies the congested look-back. Our Algorithm 5
     applies it once T can have reached the entry.
   - With an integer T, that switch falls on the step where UNsim's
     look-back can first bind, so the two agree. A later, fractional T
     left out a look-back that UNsim applies.
3. **The fractional time only where UNsim has nothing.**
   - T stays the paper's integer time for the congested look-back and
     for dissolution.
   - A second time, T_c, carries the fractional onset for the coasting
     constraint, the part of the model UNsim does not have. It follows T
     when dissolution moves T past it.
   - The exit curve is read with a kink at T_c: straight from the step's
     start to N(x_L, T_c), then straight to the step's end. Straight
     across the step it would read low there, because the link sent its
     full demand until the onset. This removed the 1–2% left at 1,900.

**Final change.** The coasting constraint (activation, anchor and onset)
runs on T_c and the kinked exit curve. The node caps start at the onset.
Everything else is as before. Both onset shares are zero unless a moving
link's receiving constraint starts to bind inside a step. `drop="ltm"`
is unchanged.

Code: `JaxModel._onset`, `_drop_from_onset` and `_exit`, and the T_c and
n_c fields of `MovingState`, in
[`engine_unsim.py`](../ripple_lab/engine_unsim.py).

**Results** ([`sensitivity.json`](../results/moving_jams/sensitivity.json)
and [`known_answers.json`](../results/moving_jams/known_answers.json)):

| Inflow (veh/h/lane) | k_S 30 | k_S 40 | k_S 60 |
|---|---:|---:|---:|
| 2,000: measured / theory (km/h) | −36.364 / −36.364 | −25.000 / −25.000 | −19.319 / −19.318 |
| 1,900: measured / theory (km/h) | −23.967 / −23.967 | −19.048 / −19.048 | −16.405 / −16.408 |

- **F1** passes: every case is within 0.04% (declared ±3%).
- **F2** passes:
  - M1 is equal to UNsim to 2×10⁻¹⁴.
  - M7 is now −25.000 km/h (was −25.7).
  - M2–M6 and M8–M11 are unchanged, apart from floating-point noise.
- **F3** passes: 258 passed, 5 xfailed.
- **E1 and route choice:** TTS is unchanged (6,580 and 9,055 veh-h for
  E1; the route-choice networks equal `ltm`). Their queues grow by the
  congested look-back, which keeps the integer T.

## Sources

- van der Gun, J. P. T., Pel, A. J., van Arem, B. (2017). Extending the Link
  Transmission Model with non-triangular fundamental diagrams and capacity
  drops. *TR-B* 98, 154–178. Accepted manuscript:
  [TU Delft repository](https://repository.tudelft.nl/record/uuid:321f2f62-9232-41f4-82db-325ca074cd87).
  Conference version (2016, DTA Sydney):
  [repository](https://repository.tudelft.nl/record/uuid:0ca37201-a0fc-47b4-994f-f3dbf2de8698).
- Han, Y., Yuan, Y., Hegyi, A., Hoogendoorn, S. (2016). New extended
  discrete first-order model to reproduce propagation of jam waves. *TRR*
  2560, 108–118. [Accepted manuscript](https://pure.tudelft.nl/ws/portalfiles/portal/10502816/New_Extended_Discrete_First_Order_Model_to_Reproduce_Propagation_of_Jam_Waves_TRR.pdf).
- Hegyi, A., Hoogendoorn, S. P. (2010). Dynamic speed limit control to
  resolve shock waves on freeways: field test results of the SPECIALIST
  algorithm. *ITSC 2010*, 519–524.
  [Infoscience](https://infoscience.epfl.ch/record/155496).
- Tampère, C. M. J., Corthout, R., Cattrysse, D., Immers, L. H. (2011). A
  generic class of first order node models. *TR-B* 45, 289–309.
