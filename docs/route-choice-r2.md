# R2: dynamic route choice with the capacity drop

**Date:** 30 Nov 2026. **Phase 1, layer L0**, checklist row "Dynamic route
choice from scenario files", second half (R1:
[route-choice-r1.md](route-choice-r1.md)). **Why:** breakdowns and re-routing
interact: a bottleneck that breaks down discharges less, which pushes drivers
elsewhere. The E1 corridor and any network where breakdowns matter can only
re-route once the capacity drop and route choice run together. R2 also gives
route choice per-step levers (lane closures, meters) in JAX.

## Method

Our capacity drop (S2, [ltm-capacity-drop-s2.md](ltm-capacity-drop-s2.md);
van der Gun, Pel and van Arem, 2017) is a node rule that clips two things
around UNsim's node model and reruns it once:

- *onset and release:* a link that cannot send all its demand is limited to
  its accelerating discharge rate, (1 − drop) × its capacity, until the queue
  at its exit has drained;
- *merging:* an outgoing link receiving less than the demand directed at it
  accepts at most its merging discharge rate, (1 − drop) × its capacity.

UNsim's DUO step (`unsim_diff.duo_simulation_step`) passes link demands and
supplies to `_duo_commodity_step`, which does the per-destination node
models. R2 puts the drop rules in front of that call, as S2 does in front of
the single-commodity node model. The one new piece is the demand *directed at*
each outgoing link, which the merging rule needs: with fixed splits it comes
from the split shares; with route choice it comes from the destination mix of
each link's departing cohort and the current routes, computed here the same
way UNsim computes its turning fractions.

No published node model combines van der Gun's drop with several
destinations that we found, so this is an extension and the tests below are
what vouch for it. Dynamic equilibria with a capacity drop need not be unique
(Boyles et al., *Transportation Network Analysis* vol. I, a lane-drop example
with three equilibria at the same travel time), so the tests check
quantities every equilibrium shares: flows, discharge rates and travel times
of the equalised routes.

## Known answers, declared before running

Drop 10%: a one-lane bottleneck (1,800 veh/h) discharges 1,620 veh/h once
queued. Same networks, demand, window (90–150 min) and update interval
(60 s) as R1. Answers from
[`known_answers.py`](../ripple_lab/known_answers.py) with the bottleneck flow
set to 1,620.

**K1, reduction.** With the drop set to 0, the new step gives R1's DUO
(UNsim's own `simulate_duo`): total time spent equal within 10⁻¹² relative,
on T1 and on T3 with the bridge.

**K2, one path.** On a single route (T1 without route 2, with a lane closure
and the drop), DUO with the drop equals the fixed-splits drop step of S2:
cumulative counts within 10⁻⁹ relative.

**K3, two routes** (T1 with the drop).

| | No drop (R1) | Drop: `avg_density` | Drop: `multipoint` |
|---|---:|---:|---:|
| b1 discharge (veh/h) | 1,800 | 1,620 | 1,620 |
| Route 2 flow (veh/h) | 900 | 1,080 | 1,080 |
| Vehicles on a1 | 166.7 / 94.6 | 166.7 | 89.7 |

**K4, dynamic Braess** (T3 with the drop). With the bridge both bottlenecks
discharge 1,620: the bridge carries 2 × 1,620 − 2,700 = 540 veh/h and each
outer route 1,080. Queue delays still equalise the routes, so the point-queue
travel time stays 450 s; with the estimators, 640.8 s (`avg_density`) and
470.5 s (`multipoint`). Without the bridge, logit routing (60 s temperature)
never sends more than a bottleneck carries, so nothing breaks down: 342 s,
as without the drop.

**K5, ramp storage.** On a single path with a metered on-ramp, DUO with the
drop and `storage=True` equals the fixed-splits model with the same settings.

### Tolerances (declared 30 Nov 2026, before the first run)

| Test | Quantity | Pass if |
|---|---|---|
| K1 | total time spent vs UNsim DUO | within 10⁻¹² relative |
| K2, K5 | cumulative counts vs fixed splits | within 10⁻⁹ relative |
| K3 | b1 discharge | 1,620 ± 1% |
| K3 | route 2 flow | 1,080 ± 5% |
| K3 | vehicles on a1, `avg_density` / `multipoint` | 166.7 ± 15% / 89.7 ± 20% |
| K4 | bridge flow | 540 ± 10% |
| K4 | mean travel time with bridge, `avg_density` / `multipoint` | 640.8 ± 15% / 470.5 ± 10% |
| K4 | mean travel time without bridge, logit 60 s | 342 ± 1% |

## How the adapter does it

`JaxModel._duo_step` follows UNsim's `duo_simulation_step` (routes every
update interval, `_duo_commodity_step` for the per-destination node models)
with three additions: per-step link capacities (lane closures, meters), the
drop rules of `JaxModel.step` around the node models, and
`JaxModel._directed` for the demand directed at each outgoing link. For
scenarios with route choice, `Engine.run(drop="ltm")` runs it in chunks of
one control period (controllers act between chunks), with `storage=True` if
asked. With `physics.capacity_drop` at 0 the same call runs route choice with
per-step levers and no drop. The bolted-on CTM rule (`drop="ctm"`) is still
refused with route choice.

## Results

Code: [`experiments/r2_route_choice_drop.py`](../experiments/r2_route_choice_drop.py)
(about 5 minutes), tests in
[`tests/test_route_choice_drop.py`](../tests/test_route_choice_drop.py).
Output: [`results/r2/`](../results/r2/).

| Test | Quantity | Known answer | Engine | Declared range | |
|---|---|---:|---:|---|---|
| K1 | drop 0 vs UNsim DUO, T1 / T3 bridge | 0 | 3·10⁻¹⁵ / 2·10⁻¹⁴ | 10⁻¹² | pass |
| K2 | one path with closure and drop vs fixed splits | 0 | 4·10⁻¹⁵ | 10⁻⁹ | pass |
| K5 | one path with meter, storage and drop vs fixed splits | 0 | 4·10⁻¹⁵ | 10⁻⁹ | pass |
| K3 `avg_density` | b1 discharge (veh/h) | 1,620 | 1,620.0 | ±1% | pass |
| K3 `avg_density` | route 2 flow (veh/h) | 1,080 | 1,080.0 | ±5% | pass |
| K3 `avg_density` | vehicles on a1 | 166.7 | 162.0 | ±15% | pass |
| K3 `multipoint` | b1 discharge (veh/h) | 1,620 | 1,494.0 | ±1% | **miss (−7.8%)** |
| K3 `multipoint` | route 2 flow (veh/h) | 1,080 | 1,170.0 | ±5% | **miss (+8.3%)** |
| K3 `multipoint` | vehicles on a1 | 89.7 | 87.8 | ±20% | pass |
| K4 `avg_density` | bridge flow (veh/h) | 540 | 540.0 | ±10% | pass |
| K4 `avg_density` | travel time with bridge (s) | 640.8 | 701.2 | ±15% | pass |
| K4 `multipoint` | bridge flow (veh/h) | 540 | 540.0 | ±10% | pass |
| K4 `multipoint` | travel time with bridge (s) | 470.5 | 556.0 | ±10% | **miss (+18%)** |
| K4 logit 60 s | travel time without bridge (s) | 342 | 342.0 | ±1% | pass |

Mean travel time (s) on the Braess network, minutes 90–150, with and without
the 10% drop:

| Routing | No bridge | No bridge, drop | Bridge | Bridge, drop |
|---|---:|---:|---:|---:|
| Fixed routes | 342.0 | 342.0 | 342.0 | 342.0 |
| DUO `avg_density` | 392.2* | 392.3* | 609.5 | 701.2 |
| DUO `multipoint` | 369.6 | 379.3 | 482.8 | 556.0 |
| DUO logit 60 s | 342.0 | 342.0 | 579.5 | 688.0 |

\* UNsim's JAX DUO; its pure-Python DUO gives 384.7 on the same case (see
finding 4).

![K3](../results/r2/fig_r2_two_routes.png)
![K4](../results/r2/fig_r2_braess.png)

## Findings

1. **The drop step with route choice is right where it can be checked
   exactly.** With no drop it equals UNsim's own DUO; on a single path, with
   a lane closure, a meter and ramp storage, it equals S2's fixed-splits drop
   step, to 10⁻¹⁵. On two routes with the `avg_density` estimator, the
   bottleneck discharges exactly 1,620 veh/h and route 2 takes exactly the
   180 veh/h the drop pushes off route 1. The Braess bridge carries exactly
   540 veh/h with both estimators.
2. **The drop makes the Braess paradox larger.** With routes fixed or with
   logit routing and no bridge, nothing breaks down and the drop costs
   nothing (342 s). The bridge saturates both bottlenecks, which then break
   down: the bridge's cost rises from +238 s to +346 s per trip with logit
   routing (+70% to +101%). The bridge flow falls from 900 to 540 veh/h,
   because both bottlenecks now carry 1,620 instead of 1,800. For the ripple
   map this is the case that matters: a lever whose adapted effect includes
   breakdowns it causes elsewhere.
3. **The three misses come from hard DUO with the `multipoint` estimator, not
   from the drop step.** With `multipoint` the equalising queue on a1 is
   short (about 90 vehicles), and the all-or-nothing switch between routes
   each period drains it: a1 has no queue at its exit 15% of the window with
   the drop (20% without), so the bottleneck idles and route 2 takes more
   than its share. R1 already showed the same at the edge of its tolerance
   (945 veh/h, discharge 1,680). With the drop each refill starts a new
   breakdown, so the effect grows. Shorter update intervals do not remove it
   (discharge 1,578 veh/h at 10 s). With `avg_density` the queue is long
   enough never to drain, and the answers hold. UNsim offers logit routing
   only with `avg_density`. The tests keep the misses as strict expected
   failures with this reason.
4. **UNsim's Python and JAX DUO break ties differently.** On the symmetric
   no-bridge network with `avg_density` both routes cost exactly the same,
   and the two implementations pick differently: 384.7 s (Python) against
   392.2 s (JAX), 2.7% apart. Everywhere else they agree to 10⁻¹⁴. R1's
   consistency test used only the bridge case and did not see this. For E2:
   avoid exact ties in test networks or use logit routing; worth reporting
   upstream (needs the project lead's OK to post).

## Not done

- Gradients through route choice with the drop: the step is written in JAX
  and runs under `jax.lax.scan`, but no gradient has been checked.
- Moving jams (inverted-lambda link model), partial compliance, the E1
  corridor as destination demand (it has no alternative routes, so route
  choice would change nothing there).
- Run time: the JAX route-choice step compiles in about 6–8 s per scenario;
  the lab test suite now takes about 6 minutes.

## Sources

- van der Gun, J. P. T., Pel, A. J., van Arem, B. (2017). Extending the Link
  Transmission Model with non-triangular fundamental diagrams and capacity
  drops. *TR-B* 98, 154–178.
  [repository](https://repository.tudelft.nl/record/uuid:321f2f62-9232-41f4-82db-325ca074cd87).
- Boyles, S. D., Lownes, N. E., Unnikrishnan, A. *Transportation Network
  Analysis*, vol. I (dynamic equilibrium with a lane drop).
  [arXiv 2502.05182](https://arxiv.org/pdf/2502.05182).
- Seo, T. (2026). UNsim 0.16.0 (`duo_simulation_step`, `_duo_commodity_step`).
  [arXiv 2604.11380](https://arxiv.org/abs/2604.11380).
- Studies of dynamic assignment on degradable networks report paradoxes where
  less capacity degradation worsens the network
  ([HKU](https://hub.hku.hk/bitstream/10722/259230/1/Content.pdf)); context
  for the ripple map, not used in the tests.
