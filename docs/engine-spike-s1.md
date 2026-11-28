# S1 engine spike: UNsim on the E1 corridor

**Date:** 29 Nov 2026. **Question:** should Ripple Lab's Phase 1 network engine
build on [UNsim](https://github.com/toruseo/UNsim) (Seo, 2026,
[arXiv 2604.11380](https://arxiv.org/abs/2604.11380); Apache 2.0) or be
written from scratch? **Code:**
[`experiments/s1_unsim_spike.py`](../experiments/s1_unsim_spike.py), using the
adapter that came out of the spike,
[`ripple_lab/engine_unsim.py`](../ripple_lab/engine_unsim.py)
([tests](../tests/test_engine_unsim.py)). **Output:**
[`results/s1/`](../results/s1/). UNsim 0.16.0, JAX 0.12.1 on CPU.

## What UNsim is

A link transmission model (LTM; Yperman, 2007) with a triangular fundamental
diagram, a priority merge (the same mid-value rule as our CTM), a FIFO diverge,
an incremental node model for general junctions, vertical origin queues, and
dynamic user-optimum route choice. Everything runs in pure Python or as pure
JAX functions under `jax.lax.scan`, so gradients come from automatic
differentiation. Differentiable parameters: free speed, jam density, capacity,
inflow and outflow capacity per link, node capacity, merge priorities, diverge
ratios, demand per time step, tolls per link and period, and a route-choice
bias. The README warns that the API, especially the differentiable part, will
change.

## How the corridor was mapped

One UNsim link per 0.5 km cell (24 links, 3 lanes then 2), with free speed,
capacity and wave speed set so jam density is 150 veh/km/lane as in our CTM.
On- and off-ramps are one-step stub links (278 m at 100 km/h). Merge priority
3:1 (our 0.75), fixed diverge ratios, 10-second steps. Demand is entered step
by step, so both engines see the same inflow. Time spent is taken from UNsim's
cumulative counts and passed through our own `summarise()`, so both engines are
scored by the same code. Ramp-stub free traversal (one step per vehicle) is not
counted as queueing.

Levers and events are set from outside:

- **Pure Python mode:** step one time step at a time and set link capacities
  (incident lanes, meter rates) between steps. ALINEA runs in the loop
  unchanged.
- **JAX mode:** UNsim's parameters hold one capacity per link. We pass
  (links × steps) arrays and give UNsim's own step function the column for the
  current step. UNsim itself is not modified, but the wrapper uses private
  names (`ScanCarry`, `_make_fake_state`, `_reconstruct_state`).

## Results

Delay in vehicle-hours (time spent minus free-flow time; free-flow time is
1,754.5 in both engines).

| Case | Normal: CTM | Normal: UNsim | Incident: CTM | Incident: UNsim |
|---|---:|---:|---:|---:|
| No control, no capacity drop | 1,728.0 | 1,729.4 | 4,092.7 | 4,121.0 |
| ALINEA, no drop | 1,676.6 | 1,677.9 | 3,913.6 | 3,941.7 |
| No control, 10% drop (UNsim: our rule bolted on) | 4,532.4 | 4,685.8 | 7,027.6 | 7,080.3 |
| ALINEA, 10% drop | 4,335.0 | 4,482.4 | 6,760.2 | 6,813.3 |
| Optimal metering, no drop: CTM LP bound vs UNsim gradient descent | 1,590.9 | 1,592.2 | 3,581.2 | 3,638.7 |

Speed on one laptop CPU (second run; the first, with other work running, was
3–5 times slower): Python mode about 0.3 s per 6-hour run; JAX forward
0.01 s, forward plus gradient 0.05 s, after 0.5 s of compilation; 300
optimisation iterations 7–8 s.

![delay](../results/s1/fig_s1_delay.png)
![time-space](../results/s1/fig_s1_time_space.png)
![optimisation](../results/s1/fig_s1_optimisation.png)

## Findings

1. **Fidelity: the engines agree.** Without capacity drop, UNsim reproduces our
   CTM within 0.1% (normal) and 0.7% (incident), with and without ALINEA. The
   density fields match; the differences are at shock fronts, which the CTM
   smears over a cell and the LTM keeps sharp, and in how the incident queue
   discharges. JAX and Python modes agree to 10⁻¹² relative.
2. **Levers can be driven from outside.** Incidents and ramp meters work in
   both modes without changing UNsim. Time-varying capacities are not part of
   UNsim's API; our wrapper works but depends on private functions.
3. **Gradients are correct.** Autodiff matches central finite differences on
   the 12 largest entries: to 10⁻⁸ relative for meter rates, 2·10⁻³ for meter
   fractions (finite differences straddle kinks there).
4. **Gradient descent reaches the optimal-control bound, with the right
   parametrisation.** Our first attempt used meter *rates* (veh/h) and did not
   move in 300 iterations. A rate above the ramp's demand is not binding, and
   a non-binding `min()` has zero gradient. That gradient is correct, but it
   gives no direction to move in. Reilly et al. (2015, *JOTA* 167:733, eq. 33)
   define the meter as a fraction u ∈ [0, 1] of what the ramp could send. With
   that, gradient descent (projected Adam) reached 1,592 vehicle-hours on the
   normal peak against the CTM LP bound of 1,591, and 3,639 against 3,581
   with the incident. The bound comes from a different model (CTM, relaxed
   LP), so near-equality cross-checks both. **Lesson for every lever:**
   parametrise it so it always acts (shares, not caps).
5. **Capacity drop does not transfer as a bolt-on.** UNsim has none. Our CTM
   rule (inflow capacity reduced while the upstream cell is congested),
   applied to LTM links, adds the right order of delay (+3.4% vs the CTM on
   the normal peak) but creates a **ghost queue**. The link after the lane
   drop holds 33 veh/km/lane instead of 18 at the same 3,600 veh/h. An LTM link
   can hold a partial queue at constant flow, so its *average* density stays
   above critical and re-triggers the drop at the next boundary. The LTM needs
   a proper capacity-drop model with explicit onset and release
   (van der Gun, Pel & van Arem, 2017, *TR-B* 98:154; a 2025 link-based model
   adds variable speed limits as well).
6. **Not tested in the spike:** speed limits (in the LTM, a time-varying free
   speed changes the link's travel-time offset, which UNsim fixes when it
   builds the scan; the 2025 model above shows a way), signals (static node
   capacity; the same per-step wrapper would apply), and dynamic route choice
   (UNsim has it; E2 will use it).

## Options for the Phase 1 engine

| | A. Build on UNsim (JAX) | B. Our own engine (PyTorch) |
|---|---|---|
| Network, merge, diverge, general nodes, origin queues | Done, and matches our CTM | To write |
| Dynamic route choice (DUO, logit) with gradients | Done | To write; the hardest part |
| Gradients | Correct here; 0.05 s per forward and backward on CPU | To write and verify |
| Capacity drop | To add (van der Gun 2017 in the LTM) | To add (our CTM rule works in a CTM) |
| Time-varying levers | Our wrapper now; ask upstream for supported per-step capacities | Native by design |
| Speed limits, signals | To add | To add |
| Risk | Young, single-author project; API "will change"; we use private names. Mitigate: pin the version, keep a thin adapter, contribute upstream | Months of engine work before any network experiment |
| Licence | Apache 2.0, compatible with our MIT code (keep its notice if we vendor) | Ours |

**Recommendation:** A. UNsim already does what would take B months (network
LTM, route choice, gradients), matches our engine where both are defined, and
its gaps (capacity drop, per-step levers, speed limits) are bounded and have
published methods. Keep our NumPy CTM as the reference engine for tests, and
keep all UNsim access behind one adapter module so switching is cheap if the
project stalls. This moves Ripple Lab from PyTorch to JAX.

**Decision (29 Nov 2026): A.** Recorded as decision 6 in the
[roadmap](../../docs/next-phase-scope-and-roadmap-2026-11-28.md#decisions-28-nov-2026).

## First steps after the decision

1. Move the adapter from the experiment into `ripple_lab/engine_unsim.py`,
   reading scenario files (spec v0.1) instead of the `Corridor` object.
   *Done 29 Nov 2026; S1 now runs through it with the same results.*
2. Implement the LTM capacity drop after van der Gun et al. (2017), and check
   it against our CTM on E1 (target: the 4,532 / 7,028 baselines, no ghost
   queues). *Done 29 Nov 2026 as S2 ([write-up](ltm-capacity-drop-s2.md)): no
   ghost queue, within 4% and 1% of those baselines, and the gap turned out to
   be the CTM's cell-size dependence, so the target itself was off.*
3. Open an upstream issue proposing supported time-varying link and node
   capacities (meters, incidents, signals), offering a pull request.
4. Then E2 on a small network with route choice.

## Sources

- Seo, T. (2026). End-to-end differentiable network traffic simulation with
  dynamic route choice. [arXiv 2604.11380](https://arxiv.org/abs/2604.11380).
- Reilly, J., Krichene, W., Delle Monache, M. L., Samaranayake, S., Goatin, P.,
  Bayen, A. (2015). Adjoint-based optimization on a network of discretized
  scalar conservation laws with applications to coordinated ramp metering.
  *JOTA* 167, 733–760. [PDF](https://bayen.berkeley.edu/sites/default/files/adjoint-based_optimization.pdf).
- van der Gun, J. P. T., Pel, A. J., van Arem, B. (2017). Extending the Link
  Transmission Model with non-triangular fundamental diagrams and capacity
  drops. *TR-B* 98, 154–178.
  [repository](https://repository.tudelft.nl/record/uuid:321f2f62-9232-41f4-82db-325ca074cd87).
- A first-order link-based flow model with variable speed limits and capacity
  drops for freeway networks (2025).
  [TU Dresden record](https://fis.tu-dresden.de/portal/en/publications/a-firstorder-linkbased-flow-model-with-variable-speed-limits-and-capacity-drops-for-freeway-networks(31377f87-b23f-4fd1-b4e9-048499d14627).html).
- Kontorinaki, M., Spiliopoulou, A., Roncoli, C., Papageorgiou, M. (2017).
  First-order traffic flow models incorporating capacity drop: overview and
  real-data validation. *TR-B* 106, 52–75.
