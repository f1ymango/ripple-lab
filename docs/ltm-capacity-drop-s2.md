# S2: capacity drop in the link transmission model

**Date:** 29 Nov 2026. **Question:** S1 found that our CTM's capacity-drop rule,
bolted onto UNsim's links, leaves a ghost queue
([engine-spike-s1.md](engine-spike-s1.md), finding 5). Can a capacity drop
built for the link transmission model (LTM) replace it, reproduce the CTM's
delays on E1, and keep gradient-based metering usable? **Code:**
[`ripple_lab/engine_unsim.py`](../ripple_lab/engine_unsim.py) (`JaxModel.step`),
[`experiments/s2_ltm_capacity_drop.py`](../experiments/s2_ltm_capacity_drop.py),
[tests](../tests/test_engine_unsim.py). **Output:**
[`results/s2/`](../results/s2/).

## Method

Van der Gun, Pel and van Arem (2017) extend the LTM with a capacity drop in
two parts: an inverted-lambda fundamental diagram for the link model (so queue
heads can move upstream as stop-and-go waves), and rules for the node model
(their section 4.5, and Algorithm 7 for the Tampère et al. node model). We
take the node rules and keep UNsim's triangular link model:

- **Onset.** A link that cannot send all of its demand at its downstream node
  is limited to its *accelerating discharge rate*, (1 − drop) × capacity,
  from that step on. The step is recomputed with the limit, so the first step
  of a breakdown flows the same as later ones (their extension of the demand
  invariance principle).
- **Merging.** An outgoing link that receives less than the demand directed
  at it accepts at most its *merging discharge rate*. Nodes keep no memory
  between steps, as in the paper.
- **Release.** The limit on a link ends once the queue at its exit has
  drained: its free-flow demand no longer exceeds the discharge rate (a
  simplification of their Algorithm 6).

Both discharge rates use the scenario's 10% drop; the paper allows the two to
differ (it used 15% and 10% on the A13). With a triangular link model this is
the special case the paper relates to Jin et al. (2015): queues discharge from
a standing head at the bottleneck, and moving jams are not represented.

The drop lives in our own step function, written from UNsim's public pieces
(demands, supplies, node transfers), so UNsim itself is unchanged. With the
drop set to zero the step reproduces UNsim's Python model to 3·10⁻¹⁴, also
with ALINEA in the loop.

## Results

Delay in vehicle-hours (free-flow time 1,754.5 in both engines), dt 10 s,
0.5 km cells.

| Case | CTM | LTM + CTM rule (S1) | LTM + van der Gun |
|---|---:|---:|---:|
| Normal, no control | 4,532.4 | 4,685.8 | 4,703.6 |
| Normal, ALINEA | 4,335.0 | 4,482.4 | 4,496.6 |
| Incident, no control | 7,027.6 | 7,080.3 | 7,090.8 |
| Incident, ALINEA | 6,760.2 | 6,813.3 | 6,823.6 |
| Peak density after the lane drop, normal (veh/km/lane) | 20 | 33 (ghost queue) | 20 |

Delay against cell size (no control, dt 4 s so the finest cells stay stable):

| Cell | CTM normal | LTM + vdG normal | CTM incident | LTM + vdG incident |
|---|---:|---:|---:|---:|
| 0.5 km | 4,529.6 | 4,700.1 | 7,002.4 | 7,094.4 |
| 0.25 km | 4,578.7 | 4,700.1 | 7,056.6 | 7,092.5 |
| 0.125 km | 4,612.8 | 4,700.1 | 7,098.0 | 7,091.6 |

Metering by gradient descent (meter fractions, projected Adam, 300
iterations) with the drop in the model:

| | Normal | Incident |
|---|---:|---:|
| No control | 4,703.6 | 7,090.8 |
| ALINEA | 4,496.6 | 6,823.6 |
| No-drop optimum (S1), run with the drop | 4,294.0 | 6,214.7 |
| Descent: where it settles (median of the last 100 iterations) | 4,045–4,067 | 6,075–6,098 |
| Descent: best plan seen | 3,073.2 | 6,073.2 |
| Lower bound: no-drop optimum | 1,592.2 | 3,634.4 |

![time-space](../results/s2/fig_s2_time_space.png)
![bottleneck](../results/s2/fig_s2_bottleneck.png)
![grid](../results/s2/fig_s2_grid.png)
![optimisation](../results/s2/fig_s2_optimisation.png)

Playback: [`results/s2/s2_playback.html`](../results/s2/s2_playback.html).

## Findings

1. **No ghost queue.** The piece after the lane drop stays at 20 veh/km/lane,
   as in the CTM (the bolted-on rule gave 33). Drops switch on exactly where
   queues stand and switch off as they clear (time-space figure, right).
   Onset and release depend on what nodes can pass, not on a piece's average
   density, which is what caused the ghost.
2. **Delays agree to within 3.8% (normal) and 0.9% (incident), and the gap is
   the CTM's.** After breakdown both engines discharge at 3,600 veh/h and
   recover at the same minute. They differ only in *when* the lane drop breaks
   down: the LTM breaks down as soon as demand exceeds capacity, while the CTM
   holds 4,000 veh/h for about five more minutes until the cell in front of
   the bottleneck fills past critical density. That wait depends on the cell
   size. As cells shrink the CTM's delay rises toward the LTM's (4,530 →
   4,579 → 4,613 on the normal peak; 7,002 → 7,098 with the incident, where it
   reaches it), while the LTM's does not move (4,700.1 at all three sizes). The
   paper argues exactly this against density-based drop rules. So the target
   set after S1, to reproduce 4,532 and 7,028, was the wrong target: those
   numbers carry the CTM's discretisation error. *Consequence:* E1's CTM
   numbers with a drop are optimistic by up to 4%; conclusions that compare
   controllers within one engine are not affected.
3. **The bolted-on rule also depends on the step.** It gives 4,686 at dt 10 s
   but 4,533 at dt 4 s on the same cells. The new model gives 4,704 and 4,700.
4. **Gradient metering beats ALINEA with the drop in the model, but the
   search is not yet reliable.** Descent settles about 10% below ALINEA on both
   peaks (normal 4,045–4,067 vs 4,497; incident 6,075–6,098 vs 6,824). On the
   normal peak it also passes plans near 3,073 (−32%), then loses them on the
   next step. With a drop, total time spent jumps when a link switches into or
   out of its discharge limit, and the gradient does not see the jump. These
   are real plans (every value is a full simulation of the exact model), but
   descent cannot hold them. The optimum lies between 1,592 (the no-drop
   optimum, a lower bound because the drop only removes capacity) and 3,073.
   The no-drop optimum itself does badly with the drop (4,294), because
   without a drop a standing queue at a bottleneck costs nothing extra.
   Optimal metering with a drop is a different problem: keep each bottleneck
   just below breakdown.
5. **Speed.** A 6-hour run with the drop takes about 4 s with ALINEA in the
   loop (360 jitted chunks), 0.7–2.6 s with compilation on the first run
   without a controller; forward plus gradient about 0.03 s after
   compilation; 300 descent iterations 9–11 s.

## What this does not cover

- **Moving jams.** Without the inverted-lambda link model, queue heads stay
  at bottlenecks and stop-and-go waves cannot form. Speed-limit control that
  dissolves waves (e.g. SPECIALIST) needs that part; add it with speed limits.
- **Separate accelerating and merging drops.** One value from the scenario
  for both; the spec can grow a second field if an experiment needs it.
- **Release** checks the link's exit queue, a simplification of Algorithm 6.

## Next

1. Metering with a drop needs an optimiser that sees breakdowns. Literature
   first: smoothed drop models for optimal control (e.g. continuous
   drop-in-density formulations used in ramp-metering optimisation), and
   constraint-based formulations that keep bottleneck demand below capacity.
   Target: hold the 3,073 plans, and close the gap to 1,592. *Done as S3
   ([write-up](metering-with-drop-s3.md)): 2,926 with CMA-ES and a gradient
   polish.*
2. Then E2 on a small network with route choice, with the drop on.

## Sources

- van der Gun, J. P. T., Pel, A. J., van Arem, B. (2017). Extending the Link
  Transmission Model with non-triangular fundamental diagrams and capacity
  drops. *TR-B* 98, 154–178. Accepted manuscript, CC BY-NC-ND 4.0:
  [TU Delft repository](https://repository.tudelft.nl/record/uuid:321f2f62-9232-41f4-82db-325ca074cd87).
- Jin, W.-L., Gan, Q.-J., Lebacque, J.-P. (2015). A kinematic wave theory of
  capacity drop. *TR-B* 81, 316–329.
- Tampère, C. M. J., Corthout, R., Cattrysse, D., Immers, L. H. (2011). A
  generic class of first order node models for dynamic macroscopic simulation
  of traffic flows. *TR-B* 45, 289–309.
- Seo, T. (2026). UNsim. [arXiv 2604.11380](https://arxiv.org/abs/2604.11380).
